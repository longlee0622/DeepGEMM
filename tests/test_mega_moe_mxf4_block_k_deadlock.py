# Regression / reproduction for the kind::mxf4 `block_k=256` deadlock.
#
# Bug
# ---
# With DG_USE_MXF4_KIND=1 (kind::mxf4, the 2-CTA dense-FP4 mainloop) the fused
# mega-MoE GEMM DEADLOCKS at degenerate token counts. `get_block_config_for_mega_moe`
# picks block_k from
#     num_expected_tokens_per_expert = num_tokens * num_ranks * num_topk / num_experts
# and ONLY the degenerate (<= 8.5 tok/expert) mxf4 branch returns block_k=256; every
# other band uses block_k=128. The mxf4 A/B producer issued a single
# `SM100_TMA_2SM_LOAD_2D` for the whole BLOCK_K. Under packed FP4 (kPackedFP4 descriptor,
# K-coord in ELEMENTS, kSwizzleAMode-byte swizzle) one load fills exactly ONE swizzle-atom
# = kSwizzleAMode*2 (== UMMA_BLOCK_K) FP4 elems in K. block_k=256 spans TWO atoms, so the
# single load under-delivers its transaction bytes and the load full_barrier never
# completes -> deadlock. kind::mxf8f6f4 uses the LOOPED tma::copy and never hangs.
#
# Fix: loop the mxf4 2SM dense-FP4 A/B load per swizzle-atom (2-nibble-correct).
# See docs/mxf4_block_k_256_deadlock.md.
#
# This test compares kind::mxf4 vs kind::mxf8f6f4 (both FP4 acts) across token counts
# that span BOTH block_k bands and asserts the end-to-end output agrees (rel-RMSE <= tol).
#
# Single-GPU repro (HANGS on the unfixed kernel at the first block_k=256 count,
# PASSES on the fixed kernel for every count):
#     python tests/test_mega_moe_mxf4_block_k_deadlock.py --num-processes 1

import argparse
import os
import random

import torch
import torch.distributed as dist

import deep_gemm
from deep_gemm.utils import per_token_cast_to_fp4
from deep_gemm.utils.dist import dist_print, init_dist


def expected_block_k(num_tokens: int, num_ranks: int, num_topk: int, num_experts: int) -> int:
    # Mirrors the mxf4 block_k selection in get_block_config_for_mega_moe.
    tokens_per_expert = float(num_tokens) * num_ranks * num_topk / num_experts
    return 256 if tokens_per_expert <= 8.5 else 128


def run_equivalence(group, num_ranks: int, num_tokens: int, args: argparse.Namespace) -> float:
    """Run kind::mxf4 and kind::mxf8f6f4 (both FP4 acts) on identical inputs and
    return the end-to-end output rel-RMSE. kind::mxf4 DEADLOCKS here (pre-fix) when
    the chosen block_k is 256."""
    hidden, intermediate_hidden = args.hidden, args.intermediate_hidden
    num_experts, num_topk = args.num_experts, args.num_topk
    num_experts_per_rank = num_experts // num_ranks
    num_max_tokens_per_rank = args.num_max_tokens_per_rank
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

    def make_buffer_and_run(use_mxf4_kind: bool):
        os.environ['DG_USE_FP4_ACTS'] = '1'
        os.environ['DG_USE_MXF4_KIND'] = '1' if use_mxf4_kind else '0'
        os.environ['DG_COMM_KERNEL_DEBUG'] = '0'
        buf = deep_gemm.get_symm_buffer_for_mega_moe(
            group, num_experts, num_max_tokens_per_rank, num_topk,
            hidden, intermediate_hidden)

        def run_once():
            buf.x[:num_tokens].copy_(x_fp4[0])
            buf.x_sf[:num_tokens].copy_(x_fp4[1])
            buf.topk_idx[:num_tokens].copy_(topk_idx)
            buf.topk_weights[:num_tokens].copy_(topk_weights)
            cumulative.zero_()
            y = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device='cuda')
            deep_gemm.fp8_fp4_mega_moe(
                y, transformed_l1_weights, transformed_l2_weights, buf,
                cumulative_local_expert_recv_stats=cumulative,
                activation_clamp=args.activation_clamp,
                fast_math=bool(args.fast_math))
            return y

        _ = run_once()
        torch.cuda.synchronize()
        y_out = run_once()
        torch.cuda.synchronize()
        buf.destroy()
        return y_out

    y_base = make_buffer_and_run(use_mxf4_kind=False)   # kind::mxf8f6f4 (looped load; never hangs)
    y_mxf4 = make_buffer_and_run(use_mxf4_kind=True)     # kind::mxf4 <-- DEADLOCKS here pre-fix if block_k==256

    y_rmse = (y_mxf4.float() - y_base.float()).pow(2).mean().sqrt().item()
    y_base_rms = y_base.float().pow(2).mean().sqrt().item()
    return y_rmse / max(y_base_rms, 1e-12)


def test(local_rank: int, num_local_ranks: int, args: argparse.Namespace):
    _, num_ranks, group = init_dist(local_rank, num_local_ranks)
    torch.manual_seed(0)
    random.seed(0)

    num_tokens_list = [int(t) for t in args.num_tokens_list.split(',')]
    all_pass = True
    dist_print('=== kind::mxf4 block_k=256 deadlock regression '
               '(mxf4 vs mxf8f6f4, both FP4 acts) ===', once_in_node=True)
    for num_tokens in num_tokens_list:
        block_k = expected_block_k(num_tokens, num_ranks, args.num_topk, args.num_experts)
        rel_rmse = run_equivalence(group, num_ranks, num_tokens, args)
        ok = rel_rmse <= args.tol
        all_pass = all_pass and ok
        band = 'block_k=256 (deadlock band, was HANG)' if block_k == 256 else 'block_k=128 (control)'
        dist_print(f'  num_tokens={num_tokens:>5}  {band:<38}  '
                   f'rel-RMSE={rel_rmse:.6f}  {"PASS" if ok else "FAIL"}', once_in_node=True)

    dist_print(f'=== verdict: {"PASS" if all_pass else "FAIL"} (tol {args.tol}) ===',
               once_in_node=True)
    assert all_pass, 'kind::mxf4 mismatch/deadlock vs kind::mxf8f6f4'

    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--num-processes', type=int, default=1)
    # Defaults (np=1, topk=8, experts=256 => tokens/expert = num_tokens/32):
    #   1, 64, 272 -> block_k=256 (<= 8.5 tok/expert; deadlocks pre-fix)
    #   320        -> block_k=128 (control)
    parser.add_argument('--num-tokens-list', type=str, default='1,64,272,320')
    parser.add_argument('--num-max-tokens-per-rank', type=int, default=8192)
    parser.add_argument('--hidden', type=int, default=4096)
    parser.add_argument('--intermediate-hidden', type=int, default=2048)
    parser.add_argument('--num-experts', type=int, default=256)
    parser.add_argument('--num-topk', type=int, default=8)
    parser.add_argument('--activation-clamp', type=float, default=10.0)
    parser.add_argument('--fast-math', type=int, default=1)
    parser.add_argument('--tol', type=float, default=0.05)
    args = parser.parse_args()

    torch.multiprocessing.spawn(test, args=(args.num_processes, args), nprocs=args.num_processes)
