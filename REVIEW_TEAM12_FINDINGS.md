# Team 12 review: findings (moe.py, mtp.py, norms.py)

Environment: conda `erav5`, torch 2.14.0+cu126, NVIDIA A10G (23 GB), CPU tests plus CUDA micro-benchmarks. Nothing here was committed or pushed.

Not runnable here, so not verified:
- `tests/gates/test_embedding_head_parity.py` was blocked on the lab repo; with the paths now set it passes (V=131072, input and head max diff 0.0, bitwise equal; 81 tests pass in total).
- `v5.kernels.triton_moe_grouped_gemm` (the CUDA grouped GEMM), `v5.dist.ep`, and `v5.model.block/rope/gsa` (used by `mtp.py`) are not in the repo. `tests/gates/_stubs.py` supplies stand-ins for the last three, **for tests only**.
- The MoE GEMM time could not be profiled (no kernel). My stand-in loop is dominated by slice-backward zero-fills and is not representative.

## 1. Correctness

| # | Where | Finding | Evidence | Status |
|---|-------|---------|----------|--------|
| C1 | `MoERouter.forward` | `T == 0` raises `ZeroDivisionError` (`E / (K*T)`). `B == 0` gives a NaN balance loss. | `test_moe_edge.py::test_empty_input` (10 cases fail on the old code) | fixed: early return; `_routed*` return empty |
| C2 | `MoERouter.update_balance` | The sign rule is not zero-mean, so `logit_bias` drifts. Plain: mean 0.34 after 5000 steps (E=96, random inputs of 256 tokens per step; with real data the rate may differ). Tiered: mean 37 after 3000 steps. With E=96 the mean usage 1/E = 0.0104 is below `tier_cap_lo` = 0.02, so every expert is permanently "below". Routing is shift-invariant, so training is unaffected, but see D1. | `tests/gates/test_moe_edge.py::test_bias_does_not_drift_with_centering`, `test_tiered_controller_runs_and_is_centred` | fixed: `MoEConfig.center_bias=True` subtracts the mean after each update. Routing is identical (`test_centering_does_not_change_routing`). |
| C3 | `MoEConfig` / `MoERouter` | `top_k > num_experts` (or 0) only fails inside `torch.topk` at the first forward. | `test_top_k_larger_than_experts_is_rejected_at_construction` | fixed: `ValueError` at construction |
| C4 | `MoEFFN._routed` | Torch reference path used an unstable `argsort`, so token order inside an expert could differ from the grouped path. | Not reproduced: unstable and stable `argsort` gave identical order on CPU and CUDA (16384x8 ids, 32 experts). | changed `stable=True` defensively only; low value, can be dropped |
| C5 | `SlidingWindowGQA.forward` | `T == 0` raises `ValueError: range() arg 3 must not be zero`. | `test_mtp_edge.py::test_length_one_and_empty` | fixed |
| C6 | `SlidingWindowGQA` | The SDPA branch lets a fully masked query (padding) attend to itself. The einsum fallback gives it 0. The two differ by ~5e-2 on those rows only. Valid rows agree to 5e-8. | `test_sdpa_and_fallback_agree_on_valid_rows` | **not changed**: padding rows never feed valid rows, but the docstring should say which behaviour is intended |
| C7 | `MTP.forward` / design | Depth j feeds `emb_all[:, t+j]`, but `doc_ids` / `attention_mask` are indexed at `t`. At a document boundary the input embedding can come from the next document. The attention mask does not prevent that. Check that the loss mask drops those targets. | read of code | **question for the lead** |
| C8 | `_AddAuxLoss` | The injected balance-loss gradient is a fixed `AUX_GRAD_SCALE`. Under fp16 `GradScaler` the main loss gradient is scaled and this one is not (bf16 is fine). `AUX_GRAD_SCALE` is a process-global list. | read of code | **note** |
| C9 | `MoERouter.forward` metrics | `z_loss` ignores the `keep` mask (balance and load do honour it). | read of code | **note** |
| C10 | tests | `test_embedding_head.py` has no test function: under pytest it collects 0 tests ("1 warning", exit 5, no failure) and the script prints `GATES_FAIL` but exits 0. A broken forward would still look green. | broke `positions()` on purpose: old = exit 0, new = exit 1 / pytest FAIL | fixed: `test_gates()` / `test_parity()` plus `sys.exit` |
| C11 | `embedding_head.py` (helper) | Id `-1` silently aliases id `V-1`. Id `>= V` raises `IndexError` on CPU and is a device assert on CUDA. | `test_out_of_range_id_raises_but_negative_id_wraps_silently` | **note** |

## 2. Tests added (81 pass on this A10G box incl. parity, 0 fail, 0 skipped; the 2 CUDA tests skip on a CPU-only machine)

- `test_moe_edge.py` (36): empty input (T=0, B=0, both, both dispatch paths, train/eval), length one, K=E, `top_k>E`, keep mask all False/partial, bias vs gate values, grouped == torch path (forward and backward), aux gradient reaches the router through `y*0`, `AUX_GRAD_SCALE`, recompute counts once, `moe_checkpoint`, buffer dtypes after `.to(bf16/fp16)`, `update_balance` sign rule, bias drift and centering, router fp32 under autocast, `combine_rows` bitwise and weight precision, `state_dict` keeps `logit_bias` and drops accumulators, a second process (gloo, 2 ranks: `update_balance` without `all_reduce` raises and the bias is identical on both ranks), CUDA determinism under `use_deterministic_algorithms`.
- `test_norms_dtype.py` (12), `test_mtp_edge.py` (16), `test_embedding_head_edge.py` (15, includes a fresh-interpreter bitwise determinism check).
- 22 of the 79 new tests fail on the original `v5/` code (`git stash` of `v5/`); the rest pin existing behaviour.

Run: `PYTHONPATH=. python -m pytest -q tests/gates` (`export V5_ROOT=$PWD`; the parity test uses the absolute lab paths you set).

## 3. Speed (A10G)

| Item | Result |
|------|--------|
| MoE combine (`combine_rows`), N=16384, K=8, d=1024, bf16 | fwd 5.06 -> 1.78 ms (2.8x), fwd+bwd 14.3 -> 6.6 ms (2.2x), peak extra memory 1025 -> 321 MB. Bitwise identical output and gradients. fp32 input: unchanged. |
| Combine plus routing weight (what the layer does) | old (bf16 `ye*w`, then combine) 6.19 ms fwd / 17.1 ms fwd+bwd; new (fp32 weight inside combine) 3.99 / 12.2 ms, and exact (see D2). |
| Other MoE parts (N=16384): router fwd 1.1 ms, `argsort` 0.12 ms, `dispatch_rows` 2.1 ms | Not compared with the GEMMs (kernel missing), so "small" is unverified; combine at 5 ms was the largest of these, which is why it was optimised. |
| **MTP block, T=8192, d=2048, 32q/8kv x 128, window 4096, doc+padding mask** | fwd+bwd 777 ms for 3 depths. **SDPA mem-efficient backward is 59% of GPU time** (459 of 772 ms), matmuls 13%. The dense boolean mask means no tile is skipped. |
| Prototype: `flex_attention` with a block mask (window, doc, padding), module level (projections + RoPE + attention + o_proj, same weights, bf16 autocast, T=8192) | `SlidingWindowGQA` fwd+bwd **224 ms -> 61 ms (3.7x)**, fwd 35 -> 18 ms. Output max diff 0.016 at scale ~4.7 (bf16). Block sparsity 74%. The earlier "~6x" compared a kernel-only flex microbenchmark (26.6 ms) with a number taken from the full-block profile and overstated it. **Not applied**: it changes mask semantics for padding rows (C6) and needs `torch.compile`. Script: `tests/bench/bench_attention_flex_vs_sdpa.py` (kernel only; the module-level comparison is not saved in the repo). |

## 4. Dtype audit

| Tensor | dtype | Notes |
|--------|-------|-------|
| `MoERouter.gate.weight` | param dtype | cast to fp32 for the matmul; autocast off (R03 S1) |
| router logits / scores / top-k weights | fp32 | `x.float()` first; sigmoid and top-k in fp32 |
| `logit_bias`, `_ema_usage` | fp32 | guarded in `_apply`; survive `.to(bf16/fp16)` (tested) |
| `_acc_load`, `_acc_assign` | fp64 | non-persistent |
| `update_balance` `frac` | fp32 | load counted in fp32 per micro-batch, exact below 16.7 M tokens |
| expert weights `W_gate/W_up/W_down` [E,d,h]/[E,h,d] | param dtype | cast to the autocast dtype per call; bf16 under autocast |
| expert activations | autocast dtype (bf16) | |
| routing weight x expert output | was bf16, now fp32 | **cast changes the result**, see D2 |
| expert combine over K | fp32 | fixed order, bitwise deterministic |
| `RMSNorm` statistics | fp32 (was fp32 even for fp64 input) | **D3** |
| `RMSNorm` gain | fp32 param | was cast to the input dtype before the multiply, giving two roundings. **D4**. Cost of the fix: see D4. |
| `RMSNormSwishGate` | follows `g` | fp32 `g` with bf16 `x` promotes the output to fp32 (pinned in a test) |
| `MTP`/`SlidingWindowGQA` q,k | fp32 after RoPE, cast to `v.dtype` for SDPA | |
| MTP softmax | SDPA kernel (fp32 accum), fp32 in fallback | |

Findings:

- **D1 (the "router-bias drop in serving" hazard, measured).** Synthetic router, E=96, K=8, 20 000 tokens, top-8 set changes when the bias is cast:

  | bias | bf16 | fp16 | dropped |
  |------|------|------|---------|
  | spread 0.05, mean 0 | 1.2% | 0.2% | 100% |
  | drifted, mean 0.34 | 9.8% | 1.2% | 100% |
  | drifted, mean 3 | 64% | 9.8% | 100% |
  | tiered drift, mean 37 | 100% | 88% | 100% |
  | same, **after centering** | 1.6-3.6% | n/a | n/a |

  Whole router in bf16 (matmul, sigmoid, bias): 28% of tokens change set. bf16 matmul only (fp32 sigmoid and bias): 0.6%. TF32 matmul: 0.1%. Conclusion: keep the router and bias in fp32 at serving and make sure `logit_bias` is exported (it is in the `state_dict`). Centering (C2) is what keeps a bf16 cast tolerable. Numbers use a synthetic router (random weights and inputs) and assumed bias offsets; the "drifted" rows are what the drift of C2 *would* produce if it accumulated as in my simulation, not measured on a real run. Rerun with a real checkpoint bias. Note that for a zero-mean bias the centered cast is not better (1.5% vs 1.2%): centering helps only when there is drift. Script: `tests/bench/measure_router_dtype.py`.
- **D2.** `ye * w.to(bf16)` rounds the routing weight to bf16 and rounds the product again: +2.3e-3 relative error on the routed output (fp32 weight: 5e-8). Fixed by applying the weight in fp32 inside `combine_rows` (also faster).
- **D3.** `RMSNorm` narrowed fp64 input to fp32 statistics (error 1.7e-7). Fixed with `promote_types(x.dtype, fp32)`. Output for fp32 input is bit-identical.
- **D4.** bf16 `RMSNorm`: mean error vs fp64 0.00188 -> 0.00113 (-40%), max 0.046 -> 0.0156 after applying the gain in fp32 before the single cast. fp16 input of 3e4 does not overflow (fp32 statistics). eps 1e-12 is fine in fp32 (zero rows stay 0). **Cost not reported in the first version:** for bf16 input ([16384, 4096], A10G) the new forward is 11% slower (fwd+bwd 17.8 -> 20.0 ms) and autograd retains 640 MB instead of 512 MB (+25%), because the fp32 normalised value is kept for the gain gradient instead of a bf16 copy. fp32 input: bit-identical, same speed and memory. If activation memory in the reversible stack is tight, the alternative is to keep the old two-step form and accept the extra rounding, or fuse it in the Triton RMSNorm kernel (planned in the docstring).
- **D5.** `moe_checkpoint` / reversible recompute: counted once (tested). DDP: `moe_ddp_ignore_names` covers all accumulators.

## Files changed

- `v5/model/norms.py`: D3, D4.
- `v5/model/moe.py`: C1, C2, C3, C4, D2, `combine_rows` speed and fp32 weights (`w` is an optional argument; I assume `v5/dist/ep.py` callers are unaffected but that file is not in the repo, so this is unverified).
- `v5/model/mtp.py`: C5.
- `tests/gates/test_embedding_head.py`, `test_embedding_head_parity.py`: real pass/fail (C10).
- New: `tests/gates/{test_moe_edge,test_norms_dtype,test_mtp_edge,test_embedding_head_edge}.py`, `tests/gates/_stubs.py`, `tests/bench/*`.

## For the lead to decide

1. `center_bias` default on: routing is unchanged, but it changes the stored bias values in checkpoints. Say if you want it off by default.
2. Whether to adopt `flex_attention` for MTP (3.7x on the attention module in my measurement).
3. Whether to keep the RMSNorm single-rounding change given the +25% retained activation memory and +11% time in bf16 (D4).
4. C6, C7 (padding-query semantics; document boundary in MTP inputs).
5. Run the Triton grouped GEMM on the new `combine_rows(..., w)` signature (the kernel is not in this repo).
