# Stream A0.5 sentinel — verifies that DG_USE_MXF4_KIND (kind::mxf4, K=64
# dense FP4 smem) produces the SAME result as the existing FP4-acts path
# (kind::mxf8f6f4, K=32 with-padding FP4 smem).
#
# Methodology:
#   - BOTH runs use FP4 activations (DG_USE_FP4_ACTS=1, feed x_fp4).
#   - One run sets DG_USE_MXF4_KIND=0 (baseline kind::mxf8f6f4 mainloops),
#     the other sets DG_USE_MXF4_KIND=1 (kind::mxf4 mainloops).
#   - mxf4 is the SAME FP4 x FP4 math via a faster instruction (UMMA_K=64,
#     dense smem, scale_vec::2X), so end-to-end `y` should agree TIGHTLY —
#     not merely within FP4 quant noise. We assert rel-RMSE <= 0.05.
#
# Pass criterion: end-to-end `y` rel-RMSE <= 0.05 between mxf4 and non-mxf4
# (both FP4 acts). Both share the same scheduler / dispatch / SwiGLU / SF.
#
# Usage:
#   bench/run_megamoe.sh --gpus 4,5 --slot 2 -- \
#       python tests/test_mega_moe_mxf4_sentinel.py --num-processes 2

import argparse
import os
import random
import sys
import torch
import torch.distributed as dist

import deep_gemm
from deep_gemm.utils import per_token_cast_to_fp8, per_token_cast_to_fp4
from deep_gemm.utils.dist import dist_print, init_dist


def test(local_rank: int, num_local_ranks: int, args: argparse.Namespace):
    rank_idx, num_ranks, group = init_dist(local_rank, num_local_ranks)
    torch.manual_seed(0)
    random.seed(0)

    num_max_tokens_per_rank = args.num_max_tokens_per_rank
    num_tokens = args.num_tokens
    hidden, intermediate_hidden = args.hidden, args.intermediate_hidden
    num_experts, num_topk = args.num_experts, args.num_topk
    num_experts_per_rank = num_experts // num_ranks
    activation_clamp = args.activation_clamp
    assert num_tokens <= num_max_tokens_per_rank

    x_bf16 = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device='cuda')
    l1_weights_bf16 = torch.randn(
        (num_experts_per_rank, intermediate_hidden * 2, hidden),
        dtype=torch.bfloat16, device='cuda')
    l2_weights_bf16 = torch.randn(
        (num_experts_per_rank, hidden, intermediate_hidden),
        dtype=torch.bfloat16, device='cuda')
    scores = torch.randn((num_tokens, num_experts), dtype=torch.float, device='cuda')
    topk_weights, topk_idx = torch.topk(scores, num_topk, dim=-1, largest=True, sorted=False)
    cumulative = torch.zeros((num_experts_per_rank,), dtype=torch.int, device='cuda')
    x_fp4 = per_token_cast_to_fp4(x_bf16, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)

    def cast_grouped_weights_to_fp4(bf16_weights):
        num_groups, n, k = bf16_weights.shape
        w = torch.empty((num_groups, n, k // 2), device='cuda', dtype=torch.int8)
        w_sf = torch.empty((num_groups, n, k // 32), device='cuda', dtype=torch.float)
        for i in range(num_groups):
            w[i], w_sf[i] = per_token_cast_to_fp4(bf16_weights[i], use_ue8m0=True, gran_k=32)
        w_sf = deep_gemm.transform_sf_into_required_layout(w_sf, n, k, (1, 32), num_groups)
        return w, w_sf

    l1_weights_fp4 = cast_grouped_weights_to_fp4(l1_weights_bf16)
    l2_weights_fp4 = cast_grouped_weights_to_fp4(l2_weights_bf16)
    transformed_l1_weights, transformed_l2_weights = \
        deep_gemm.transform_weights_for_mega_moe(l1_weights_fp4, l2_weights_fp4)

    # Both runs use FP4 acts; only DG_USE_MXF4_KIND flips. The symm buffer
    # sizing is identical for both (mxf4 doesn't change the symm `x` slot — it
    # is still packed E2M1 hidden/2 from FP4 acts). We still re-allocate per
    # run for symmetry with the l1 sentinel.
    def make_buffer_and_run(use_mxf4_kind: bool):
        os.environ['DG_USE_FP4_ACTS'] = '1'
        os.environ['DG_USE_MXF4_KIND'] = '1' if use_mxf4_kind else '0'
        os.environ['DG_COMM_KERNEL_DEBUG'] = '0'
        buf = deep_gemm.get_symm_buffer_for_mega_moe(
            group, num_experts,
            num_max_tokens_per_rank, num_topk,
            hidden, intermediate_hidden
        )
        x_src = x_fp4

        def run_once():
            buf.x[:num_tokens].copy_(x_src[0])
            buf.x_sf[:num_tokens].copy_(x_src[1])
            buf.topk_idx[:num_tokens].copy_(topk_idx)
            buf.topk_weights[:num_tokens].copy_(topk_weights)
            cumulative.zero_()
            y = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device='cuda')
            deep_gemm.fp8_fp4_mega_moe(
                y, transformed_l1_weights, transformed_l2_weights, buf,
                cumulative_local_expert_recv_stats=cumulative,
                activation_clamp=activation_clamp,
                fast_math=bool(args.fast_math)
            )
            return y, cumulative.clone()

        _ = run_once()
        torch.cuda.synchronize()
        y_out, _ = run_once()
        torch.cuda.synchronize()
        buf.destroy()
        return y_out

    # Baseline: FP4 acts, kind::mxf8f6f4.
    y_base = make_buffer_and_run(use_mxf4_kind=False)
    # mxf4: FP4 acts, kind::mxf4.
    y_mxf4 = make_buffer_and_run(use_mxf4_kind=True)

    y_diff = (y_mxf4.float() - y_base.float()).abs()
    y_rmse = y_diff.pow(2).mean().sqrt().item()
    y_base_rms = y_base.float().pow(2).mean().sqrt().item()
    rel_rmse = y_rmse / max(y_base_rms, 1e-12)

    dist_print(f'=== A0.5 sentinel — y rel-RMSE (mxf4 vs mxf8f6f4, both FP4 acts) ===',
               once_in_node=True)
    dist_print(f'  y_base RMS:       {y_base_rms:.6f}', once_in_node=True)
    dist_print(f'  y_rmse:           {y_rmse:.6f}', once_in_node=True)
    dist_print(f'  rel-RMSE:         {rel_rmse:.6f}', once_in_node=True)
    dist_print(f'  target:           <= 0.05 (same FP4 math, faster instruction)',
               once_in_node=True)
    dist_print(f'  verdict:          {"PASS" if rel_rmse <= 0.05 else "FAIL"}',
               once_in_node=True)

    dist_print(f'\n  y_base [0, :8]:  {y_base[0, :8].cpu().tolist()}',
               once_in_node=True)
    dist_print(f'  y_mxf4 [0, :8]:  {y_mxf4[0, :8].cpu().tolist()}',
               once_in_node=True)

    assert rel_rmse <= 0.05, \
        f'A0.5 mxf4 mismatch: y rel-RMSE {rel_rmse:.6f} > 0.05'

    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--num-processes', type=int, default=2)
    parser.add_argument('--num-max-tokens-per-rank', type=int, default=8192)
    parser.add_argument('--num-tokens', type=int, default=1024)
    parser.add_argument('--hidden', type=int, default=1024)
    parser.add_argument('--intermediate-hidden', type=int, default=512)
    parser.add_argument('--num-experts', type=int, default=8)
    parser.add_argument('--num-topk', type=int, default=2)
    parser.add_argument('--activation-clamp', type=float, default=10.0)
    parser.add_argument('--fast-math', type=int, default=1)
    args = parser.parse_args()

    num_processes = args.num_processes
    torch.multiprocessing.spawn(test, args=(num_processes, args), nprocs=num_processes)
