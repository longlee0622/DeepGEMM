# kind::mxf4 `block_k=256` deadlock — root cause, reproduction, and fix

## Symptom

The fused mega-MoE GEMM with `DG_USE_MXF4_KIND=1` (kind::mxf4 — the 2-CTA dense-FP4
mainloop, UMMA_K=64) **deadlocks** at degenerate token counts (few tokens per expert,
e.g. low-batch decode / RL long-tail rollout). The default FP4-acts path
(kind::mxf8f6f4) does **not** hang on the same inputs.

The hang is a stuck load `full_barrier`: the MMA never advances past the A/B load wait,
so it never raises `tmem_full`; the L1 epilogue then blocks on the tmem wait and never
posts the L2 arrival mask, and the L2 A-load spins forever. The first-observed symptom is
usually the downstream L2 spin, but the origin is the L1 GEMM load barrier.

## Root cause: the trigger is `block_k=256`, not "degenerate M"

`get_block_config_for_mega_moe` (`csrc/jit_kernels/heuristics/mega_moe.hpp`) selects the
block config from

    num_expected_tokens_per_expert = num_tokens * num_ranks * num_topk / num_experts

Only the degenerate `<= 8.5 tok/expert` **mxf4** branch returns `block_k=256`
(`{cluster=2, block_m=32, store_block_m=16, block_k=256, warpgroups=2}`); every other
band uses `block_k=128`. So the trigger is specifically **`block_k=256`**, which only the
degenerate mxf4 path ever selects.

The mxf4 A-load (and B-load) producer in
`deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh` issued a **single**
`cute::SM100_TMA_2SM_LOAD_2D` for the whole `BLOCK_K`. Under packed FP4 the A descriptor
is `kPackedFP4`: its K-coordinate is in FP4 **elements** and it carries a
`kSwizzleAMode`-byte swizzle, where `kSwizzleAMode = UMMA_BLOCK_K / 2 = 64`. One
`SM100_TMA_2SM_LOAD_2D` therefore fills exactly **one swizzle-atom** =
`kSwizzleAMode * 2 = 128` FP4 elements in K (== `UMMA_BLOCK_K`).

- At `block_k=128` the box is exactly **one** atom → the single load delivers it fully →
  the armed `expect_tx` is satisfied → no hang.
- At `block_k=256` the box spans **two** atoms, but the single load delivers only **one**
  → transaction bytes are short by half → the load `full_barrier` never reaches zero →
  **deadlock**.

kind::mxf8f6f4 never hangs even when its degenerate config also uses `block_k=256`,
because it issues the load through DeepGEMM's `tma::copy`, which **loops**
`SM100_TMA_2SM_LOAD_2D` over swizzle-atoms.

### Isolation (block_k sweep)

Single GPU, `--num-processes 1 --num-topk 8 --num-experts 256` ⇒ tokens/expert = `nt/32`.
The `nt = 272 → 273` boundary flips **only** `block_k` (256→128); `block_m`,
`store_block_m`, cluster size, and warpgroups are identical across it, and `nt=273` is
still degenerate-M (a single partial block):

| num_tokens | tok/expert | block_k | result (pre-fix) |
|-----------:|-----------:|--------:|------------------|
| 1, 8, 64, 272 | ≤ 8.5 | **256** | **HANG** |
| 273, 320, 1024 | > 8.5 | **128** | pass (rel-RMSE 0) |

`block_k=128` passing even at degenerate M proves the trigger is `block_k=256`, not the
token count. It also explains why `valid_m` padding / `expect_tx` tweaks / non-leader
offset changes — all attempted at `block_k=256` — could not help: none of them can
conjure the second atom's bytes that the single load never issued.

## Fix

Loop the mxf4 2-CTA dense-FP4 **A-load and B-load** per swizzle-atom, like `tma::copy`,
but **2-nibble-correct**: advance the descriptor K-coordinate by the **element** atom
(`kSwizzleAMode * 2`) while the smem destination advances by the **byte** atom
(`kSwizzleAMode`):

    constexpr uint32_t kAAtomElems = kSwizzleAMode * 2;            // == UMMA_BLOCK_K
    for (uint32_t i = 0; i < BLOCK_K / kAAtomElems; ++ i)
        SM100_TMA_2SM_LOAD_2D::copy(tensor_map_a, barrier, EVICT_NORMAL,
            reinterpret_cast<uint8_t*>(smem_a) + i * LOAD_BLOCK_M * kSwizzleAMode,  // byte atom
            k_idx + i * kAAtomElems, m_idx);                                        // element atom

`tma::copy` cannot be reused directly because it ties both the smem byte-stride and the
descriptor element-coordinate to a single `BLOCK_INNER_ATOM`, which mis-strides sub-byte
FP4. `expect_tx` is left unchanged — it already arms the full box; the loop now actually
delivers it. At `block_k=128` the loop runs exactly once → byte-identical to the previous
single-load path (zero regression). The MMA already consumes smem in
`UMMA_BLOCK_K`(= 128 FP4 = 64 B)-atom-major order, so the per-atom load fills exactly the
layout the MMA expects.

Changed: the `kUseMxf4Kind` branches of the A and B producers in
`deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh`.

## Reproduction / regression test

`tests/test_mega_moe_mxf4_block_k_deadlock.py` compares kind::mxf4 vs kind::mxf8f6f4
(both FP4 acts, identical inputs) across token counts spanning both `block_k` bands and
asserts the end-to-end output matches (rel-RMSE ≤ 0.05). Single-GPU:

    python tests/test_mega_moe_mxf4_block_k_deadlock.py --num-processes 1

- On the **unfixed** kernel it **hangs** at the first `block_k=256` token count
  (`num_tokens=1`).
- On the **fixed** kernel every token count passes at rel-RMSE `0.000000`.

(The pre-existing `tests/test_mega_moe_mxf4_sentinel.py` uses *balanced* defaults
— `num_tokens=1024`, which lands in `block_k=128` — so it does **not** exercise this
deadlock; this test deliberately includes the degenerate `block_k=256` counts.)

## Validation

With the fix, the regression test passes across `num_tokens ∈ {1, 8, 64, 272}`
(`block_k=256`, previously hung) and `{273, 320, 1024}` (`block_k=128`) at rel-RMSE
`0.000000` (single GPU, `--num-processes 1`).
