#pragma once

#include <torch/python.h>

#include "../../jit/compiler.hpp"
#include "../../jit/kernel_runtime.hpp"
#include "../../utils/exception.hpp"
#include "../../utils/format.hpp"
#include "runtime_utils.hpp"

#include <deep_gemm/layout/mega_moe.cuh>
#include <deep_gemm/layout/sym_buffer.cuh>

#include "../heuristics/mega_moe.hpp"

namespace deep_gemm {

class SM100FP8FP4MegaMoERuntime final : public LaunchRuntime<SM100FP8FP4MegaMoERuntime> {
public:
    struct Args {
        // Templated arguments
        int num_max_tokens_per_rank;
        int hidden, intermediate_hidden;
        int num_experts, num_topk;
        int num_ranks;
        float activation_clamp;
        bool fast_math;
        bool use_fp4_acts;
        // Stream A0.5: when set, run kind::mxf4 (K=64 dense) instead of
        // kind::mxf8f6f4 (K=32 with-padding) for both L1 and L2 mainloops.
        // Only honored when `use_fp4_acts` is also set.
        bool use_mxf4_kind;
        bool use_fp8_combine;
        MegaMoEConfig config;

        // Runtime arguments
        void* y;
        int* cumulative_local_expert_recv_stats;
        int num_tokens;
        layout::SymBuffer<> sym_buffer_ptrs;

        // Tensormap
        CUtensorMap tensor_map_l1_acts;
        CUtensorMap tensor_map_l1_acts_sf;
        CUtensorMap tensor_map_l1_weights;
        CUtensorMap tensor_map_l1_weights_sf;
        CUtensorMap tensor_map_l1_output;
        CUtensorMap tensor_map_l2_acts;
        CUtensorMap tensor_map_l2_acts_sf;
        CUtensorMap tensor_map_l2_weights;
        CUtensorMap tensor_map_l2_weights_sf;

        // Launch configs
        LaunchArgs launch_args;
    };

    static std::string generate_impl(const Args& args) {
        return fmt::format(R"(
#include <deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&sm100_fp8_fp4_mega_moe_impl<
        {},
        {}, {},
        {}, {},
        {},
        {}, {}, {},
        {},
        {}, {},
        {},
        {},
        {},
        {}, {}, {},
        {}, {},
        {},
        {},
        {},
        {}, {}, {}
    >);
}};
)", args.num_max_tokens_per_rank,
    args.hidden, args.intermediate_hidden,
    args.num_experts, args.num_topk,
    args.config.num_experts_per_wave,
    args.config.block_m, args.config.block_n, args.config.block_k,
    args.config.store_block_m,
    args.config.sf_block_m, args.config.sf_block_n,
    args.config.num_max_pool_tokens,
    args.config.num_padded_sf_pool_tokens,
    args.config.num_stages,
    args.config.num_bytes_per_pull,
    args.config.num_dispatch_threads, args.config.num_non_epilogue_threads, args.config.num_epilogue_threads,
    args.launch_args.grid_dim.first, args.num_ranks,
    to_string(args.activation_clamp),
    args.fast_math ? "true" : "false",
    args.use_fp4_acts ? "true" : "false",
    args.use_mxf4_kind ? "true" : "false",
    args.use_fp8_combine ? "true" : "false");
    }

    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args args) {
        // TODO: optimize `args` copy
        DG_CUDA_UNIFIED_CHECK(launch_kernel(kernel, config,
            args.y,
            args.cumulative_local_expert_recv_stats,
            args.num_tokens,
            args.sym_buffer_ptrs,
            args.tensor_map_l1_acts,
            args.tensor_map_l1_acts_sf,
            args.tensor_map_l1_weights,
            args.tensor_map_l1_weights_sf,
            args.tensor_map_l1_output,
            args.tensor_map_l2_acts,
            args.tensor_map_l2_acts_sf,
            args.tensor_map_l2_weights,
            args.tensor_map_l2_weights_sf
        ));
    }
};

static void sm100_fp8_fp4_mega_moe(
    const torch::Tensor& y,
    const torch::Tensor& l1_acts, const torch::Tensor& l1_acts_sf,
    const torch::Tensor& l2_acts, const torch::Tensor& l2_acts_sf,
    const torch::Tensor& l1_weights, const torch::Tensor& l2_weights,
    const torch::Tensor& l1_weights_sf, const torch::Tensor& l2_weights_sf,
    const std::optional<torch::Tensor> cumulative_local_expert_recv_stats,
    const std::vector<int64_t>& sym_buffer_ptrs,
    const int& rank_idx, const int& num_max_tokens_per_rank,
    const int& num_experts_per_rank,
    const int& num_tokens, const int& num_topk,
    const int& hidden, const int& intermediate_hidden,
    const float& activation_clamp,
    const bool& fast_math,
    const bool& use_mxf4_kind = false
) {
    const auto num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    const auto num_experts = num_experts_per_rank * num_ranks;
    const auto num_padded_sf_pool_tokens = static_cast<int>(l1_acts_sf.size(0));

    // Stream A0.2: when `DG_USE_FP4_ACTS` is set, the L1 epilogue output (and
    // hence the L2 phase's A operand, `l2_acts`) is packed E2M1 (FP4) instead
    // of dense E4M3 (FP8). The L1 input activations stay FP8.
    const bool use_fp4_acts = get_env<int>("DG_USE_FP4_ACTS") != 0;

    // Stream B: when `DG_USE_FP8_COMBINE` is set, the L2 epilogue ships the
    // combine (second all-to-all) tokens as FP8 E4M3 + per-(token, N=128)
    // UE8M0 SF over NVLink instead of BF16. Independent of `use_fp4_acts`.
    const bool use_fp8_combine = get_env<int>("DG_USE_FP8_COMBINE") != 0;

    // Heuristics
    const auto config = get_mega_moe_config(
        num_ranks, num_experts, num_experts_per_rank,
        num_max_tokens_per_rank, num_tokens, num_topk, hidden, intermediate_hidden, num_padded_sf_pool_tokens,
        use_fp4_acts, use_mxf4_kind);

    // Make tensormap
    constexpr int kGranK = 32;
    const int sf_smem_outer_dim = config.block_k / (kGranK * 4);
    // Stream A0.5: when `use_mxf4_kind` is on, the GEMM-operand TMA descriptors
    // (l1/l2 acts AND weights) switch from `_ALIGN16B` (FP4 with-padding,
    // unpacked into smem 1 B/elem) to `_ALIGN8B` (dense FP4, 2 nibbles/byte).
    // `make_tma_2d_desc(..., fp4_unpacked_smem=false)` selects the dense
    // descriptor dtype and sets `smem_inner_dim = swizzle_mode * 2`, so we pass
    // the halved swizzle mode (128 -> 64). The gmem layout is unchanged (the
    // underlying buffers are still packed FP4 nibbles); only how TMA expands
    // them into smem changes. SF descriptors and the L1 output map are unchanged.
    const bool fp4_unpacked = not use_mxf4_kind;
    const int swizzle_acts = use_mxf4_kind ? config.swizzle_acts_mode / 2
                                           : config.swizzle_acts_mode;
    const int swizzle_weights = use_mxf4_kind ? config.swizzle_weights_mode / 2
                                              : config.swizzle_weights_mode;
    // Stream A0.0b: under FP4 acts, `l1_acts` is already the packed-E2M1
    // (kPackedFP4) int8 view (width `hidden / 2`, slot stride `hidden`). Build
    // the acts map like the weights map (`hidden` element extent, 128B
    // swizzle) so the kernel reads it as E2M1-unpacksmem. Pass the byte slot
    // stride (= `hidden`) as the outer stride.
    const auto tensor_map_l1_acts = make_tma_2d_desc(l1_acts,
                                                     hidden, config.num_max_pool_tokens,
                                                     config.block_k, config.load_block_m,
                                                     static_cast<int>(l1_acts.stride(-2)),
                                                     swizzle_acts, /*swizzle_base=*/0,
                                                     /*allow_tf32=*/false,
                                                     /*fp4_unpacked_smem=*/fp4_unpacked);
    const auto tensor_map_l1_acts_sf = make_tma_sf_desc(cute::UMMA::Major::MN, l1_acts_sf,
                                                        config.num_padded_sf_pool_tokens, hidden,
                                                        config.sf_block_m, kGranK,
                                                        1, 0, 0, false,
                                                        sf_smem_outer_dim);
    const auto tensor_map_l1_weights = make_tma_2d_desc(l1_weights,
                                                        hidden, num_experts_per_rank * intermediate_hidden * 2,
                                                        config.block_k, config.load_block_n,
                                                        static_cast<int>(l1_weights.stride(-2)),
                                                        swizzle_weights, /*swizzle_base=*/0,
                                                        /*allow_tf32=*/false,
                                                        /*fp4_unpacked_smem=*/fp4_unpacked);
    const auto tensor_map_l1_weights_sf = make_tma_sf_desc(cute::UMMA::Major::MN, l1_weights_sf,
                                                           intermediate_hidden * 2, hidden,
                                                           config.block_n, kGranK,
                                                           num_experts_per_rank, 0, 0, false,
                                                        sf_smem_outer_dim);
    // NOTES: L1 output and L2 activations are essentially the same tensor.
    // Post-SwiGLU output N width is `BLOCK_N / 2` per input tile.
    //
    // Stream A0.2: under FP4 acts, the L1 output is packed E2M1. The epilogue
    // writes raw packed nibbles (`intermediate_hidden / 2` bytes per row) to
    // canonical dense smem (no swizzle), so the output descriptor is a plain
    // byte-exact (swizzle=0) int8 map of half the inner width. The L2 acts map
    // reads those packed bytes back as E2M1-unpacksmem — built exactly like the
    // weights map (FP4-packed int8 view, `intermediate_hidden` element extent,
    // 128B swizzle).
    const auto l2_acts_packed_fp4 = l2_acts.view(torch::kInt8)
        .slice(-1, 0, intermediate_hidden / 2);
    // L1 output: byte-exact packed-nibble store. Keep the FP8 (= UINT8 TMA)
    // dtype so this is a plain byte copy (NOT the FP4 unpacksmem expansion);
    // halve the inner extent / box to packed bytes and use swizzle=0 to match
    // the dense smem the epilogue writes.
    const auto tensor_map_l1_output = use_fp4_acts
        ? make_tma_2d_desc(l2_acts,
                           intermediate_hidden / 2, config.num_max_pool_tokens,
                           config.block_n / 4, config.store_block_m,
                           static_cast<int>(l2_acts.stride(-2)),
                           /* swizzle */ 0)
        : make_tma_2d_desc(l2_acts,
                           intermediate_hidden, config.num_max_pool_tokens,
                           config.block_n / 2, config.store_block_m,
                           static_cast<int>(l2_acts.stride(-2)),
                           config.swizzle_acts_mode / 2);
    const auto tensor_map_l2_acts = use_fp4_acts
        ? make_tma_2d_desc(l2_acts_packed_fp4,
                           intermediate_hidden, config.num_max_pool_tokens,
                           config.block_k, config.load_block_m,
                           static_cast<int>(l2_acts_packed_fp4.stride(-2)),
                           swizzle_acts, /*swizzle_base=*/0,
                           /*allow_tf32=*/false,
                           /*fp4_unpacked_smem=*/fp4_unpacked)
        : make_tma_2d_desc(l2_acts,
                           intermediate_hidden, config.num_max_pool_tokens,
                           config.block_k, config.load_block_m,
                           static_cast<int>(l2_acts.stride(-2)),
                           config.swizzle_acts_mode);
    const auto tensor_map_l2_acts_sf = make_tma_sf_desc(cute::UMMA::Major::MN, l2_acts_sf,
                                                        config.num_padded_sf_pool_tokens, intermediate_hidden,
                                                        config.sf_block_m, kGranK,
                                                        1, 0, 0, false,
                                                        sf_smem_outer_dim);
    const auto tensor_map_l2_weights = make_tma_2d_desc(l2_weights,
                                                        intermediate_hidden, num_experts_per_rank * hidden,
                                                        config.block_k, config.load_block_n,
                                                        static_cast<int>(l2_weights.stride(-2)),
                                                        swizzle_weights, /*swizzle_base=*/0,
                                                        /*allow_tf32=*/false,
                                                        /*fp4_unpacked_smem=*/fp4_unpacked);
    const auto tensor_map_l2_weights_sf = make_tma_sf_desc(cute::UMMA::Major::MN, l2_weights_sf,
                                                           hidden, intermediate_hidden,
                                                           config.block_n, kGranK,
                                                           num_experts_per_rank, 0, 0, false,
                                                           sf_smem_outer_dim);

    // Stats can be optional
    int* cumulative_local_expert_recv_stats_ptr = nullptr;
    if (cumulative_local_expert_recv_stats.has_value())
        cumulative_local_expert_recv_stats_ptr = cumulative_local_expert_recv_stats->data_ptr<int>();

    // Launch
    const auto num_sms = device_runtime->get_num_sms();
    const SM100FP8FP4MegaMoERuntime::Args args = {
        .num_max_tokens_per_rank = num_max_tokens_per_rank,
        .hidden = hidden, .intermediate_hidden = intermediate_hidden,
        .num_experts = num_experts, .num_topk = num_topk,
        .num_ranks = num_ranks,
        .activation_clamp = activation_clamp,
        .fast_math = fast_math,
        .use_fp4_acts = use_fp4_acts,
        .use_mxf4_kind = use_mxf4_kind,
        .use_fp8_combine = use_fp8_combine,
        .config = config,
        .y = y.data_ptr(),
        .cumulative_local_expert_recv_stats = cumulative_local_expert_recv_stats_ptr,
        .num_tokens = num_tokens,
        .sym_buffer_ptrs = layout::SymBuffer<>(sym_buffer_ptrs, rank_idx),
        .tensor_map_l1_acts = tensor_map_l1_acts,
        .tensor_map_l1_acts_sf = tensor_map_l1_acts_sf,
        .tensor_map_l1_weights = tensor_map_l1_weights,
        .tensor_map_l1_weights_sf = tensor_map_l1_weights_sf,
        .tensor_map_l1_output = tensor_map_l1_output,
        .tensor_map_l2_acts = tensor_map_l2_acts,
        .tensor_map_l2_acts_sf = tensor_map_l2_acts_sf,
        .tensor_map_l2_weights = tensor_map_l2_weights,
        .tensor_map_l2_weights_sf = tensor_map_l2_weights_sf,
        .launch_args = LaunchArgs(num_sms,
                                  config.num_dispatch_threads + config.num_non_epilogue_threads + config.num_epilogue_threads,
                                  config.smem_size, 2)
    };

    const auto code = SM100FP8FP4MegaMoERuntime::generate(args);
    const auto runtime = compiler->build("sm100_fp8_fp4_mega_moe", code);
    SM100FP8FP4MegaMoERuntime::launch(runtime, args);
}

} // namespace deep_gemm
