# Team 12 review, PR 1: correctness fixes (moe.py, mtp.py, embedding gate scripts)

Environment: conda `erav5`, torch 2.14.0+cu126, NVIDIA A10G (23 GB). Nothing here was pushed or opened as a PR by the agent.

The bf16 numerics changes (routing-weight multiply, RMSNorm gain order and fp64 fix, stable argsort) are NOT in this PR. They are in PR 2 with a before/after table on normal input.

Not runnable here, or not verified:
- `tests/gates/test_embedding_head_parity.py` needs the lab repo (`$V5_LAB`). The committed file uses the placeholder form. It passes when pointed at the lab paths (`era-v5-lab/teams/05-architecture/harness`, `era-v5-lab/teams/04-ke2/results/tables/raw_table_P32.npz`).
- `v5.kernels.triton_moe_grouped_gemm`, `v5.dist.ep` and `v5.model.block/rope/gsa` are not in the repo. `tests/gates/_stubs.py` supplies stand-ins for the last three, for tests only.
- MoE expert GEMM time was not profiled (no kernel in the repo).

## 1. Correctness: fixed

| # | Where | Finding | Evidence | Status |
|---|-------|---------|----------|--------|
| C1 | `MoERouter.forward` | `T == 0` raises `ZeroDivisionError`. `B == 0` gives a NaN balance loss. | `test_moe_edge.py::test_empty_input` | fixed: early return; grouped and torch routed paths return empty for N=0 |
| C2 | `MoERouter.update_balance` | The sign rule is not zero-mean, so `logit_bias` drifts (simulated: mean 0.34 after 5000 steps, E=96, random inputs). Routing is shift-invariant. | `test_bias_does_not_drift_with_centering` | new option `MoEConfig.center_bias`, **default off** (unchanged behaviour). Subtracts the mean after each update when on. |
| C3 | `MoEConfig` / `MoERouter` | `top_k > num_experts` (or 0) only failed inside `torch.topk` at the first forward. | `test_top_k_larger_than_experts_is_rejected_at_construction` | fixed: `ValueError` at construction |
| C4 | `SlidingWindowGQA.forward` | `T == 0` raises `ValueError: range() arg 3 must not be zero`. | `test_mtp_edge.py::test_length_one_and_empty` | fixed |
| C5 | `tests/gates/test_embedding_head.py`, `test_embedding_head_parity.py` | No test function: pytest collected 0 tests, and the script exited 0 on `GATES_FAIL`. | broke `positions()` on purpose: old exit 0, new exit 1 and a pytest failure | fixed: `test_gates()` / `test_parity()` and `sys.exit` |

Noted, not changed:

- C6: the SDPA branch lets a fully masked (padding) query attend to itself; the einsum fallback gives it 0. Valid rows agree (`test_sdpa_and_fallback_agree_on_valid_rows`). Maintainers to decide which is intended.
- C7: MTP depth j reads `emb_all[:, t+j]`, but `doc_ids` and `attention_mask` are indexed at `t`. At a document boundary, the input embedding can come from the next document. Check that the loss mask drops those targets.
- C8: the injected balance-loss gradient is a fixed `AUX_GRAD_SCALE`. Under fp16 `GradScaler` the main gradient is scaled and this one is not (bf16 is fine). `AUX_GRAD_SCALE` is process-global.
- C9: `z_loss` ignores the `keep` mask (balance and load honour it).
- C10: embedding helper: id `-1` silently aliases id `V-1`. Id `>= V` raises `IndexError` on CPU and is a device assert on CUDA.

## 2. Tests

Run: `export V5_ROOT=$PWD; PYTHONPATH=. python -m pytest -q tests/gates --ignore=tests/gates/test_embedding_head_parity.py`

Result on this box: **65 passed**, 0 failed. Parity test passes when run with the lab paths (see above).

- `test_moe_edge.py` (33): empty input (T=0, B=0, both dispatch paths, train and eval), length one, K=E, `top_k > E`, keep mask all False or partial, bias vs gate values, grouped vs torch path (forward and backward), aux-gradient reaches the router, `AUX_GRAD_SCALE`, recompute counts once, `moe_checkpoint`, buffer dtypes after `.to(bf16/fp16)`, `update_balance` sign rule, bias drift and centering, router fp32 under autocast, `state_dict` keeps `logit_bias` and drops accumulators, two-process gloo bias update.
- `test_mtp_edge.py` (16), `test_embedding_head_edge.py` (15, includes a fresh-interpreter determinism check), `test_embedding_head.py` (`test_gates`).
- I did not re-measure how many of these fail on the original code in this PR. An earlier run on the combined set had 22 failures on the original code.

## 3. Speed (A10G)

| Item | Result |
|------|--------|
| **MTP attention** (`SlidingWindowGQA`, T=8192, d=2048, 32q/8kv x 128, window 4096, doc + padding mask, bf16 autocast, module level: projections, RoPE, attention, o_proj) | forward+backward 224 ms -> 61 ms (3.7x) with `flex_attention`; forward 35 -> 18 ms. Output max diff 0.016 at scale ~4.7 (bf16). Block sparsity 74%. **Not applied**: it changes padding-row semantics (C6) and needs `torch.compile`. |
| MTP block profile, same shape, 3 depths | fwd+bwd 777 ms; SDPA mem-efficient backward is 59% of GPU time (459 of 772 ms). |

The MoE combine speed numbers are in PR 2, because that change is part of the numerics PR.

Script for the attention kernel only: `tests/bench/bench_attention_flex_vs_sdpa.py`. The module-level comparison is not saved in the repo.

## 4. Dtype

Dtype findings are in PR 2 (`REVIEW_TEAM12_NUMERICS.md`). One item stays here:

- **Router bias cast in serving.** Synthetic router (random weights, assumed bias offsets, not a real run), E=96, K=8: the share of tokens whose top-8 experts change when `logit_bias` is cast. Script: `tests/bench/measure_router_dtype.py`.

  | Bias | bf16 | fp16 | Dropped |
  |------|------|------|---------|
  | spread 0.05, mean 0 | 1.2% | 0.2% | 100% |
  | drifted, mean 0.34 | 9.8% | 1.2% | 100% |
  | drifted, mean 3 | 64% | 9.8% | 100% |
  | tiered drift, mean 37 | 100% | 88% | 100% |

  Keep the router and bias in fp32 at serving. Confirm on a real checkpoint before relying on these numbers.

## Files changed in PR 1

- `v5/model/moe.py`: C1, C2 (option, off by default), C3. Routed paths: N=0 guard only.
- `v5/model/mtp.py`: C4.
- `tests/gates/test_embedding_head.py`, `test_embedding_head_parity.py`: C5.
- New tests: `tests/gates/test_moe_edge.py`, `test_mtp_edge.py`, `test_embedding_head_edge.py`, `tests/gates/_stubs.py`.
- New benches: `tests/bench/bench_attention_flex_vs_sdpa.py`, `profile_mtp.py`, `measure_router_dtype.py`.

## Decisions for maintainers

1. `center_bias` stays off by default (TSAI decides later). Routing is expected to be identical either way; I verified identical routing for a fixed bias shift, not over a full training run.
2. Adopt `flex_attention` for MTP? (3.7x on the module; changes padding-row semantics, C6.)
3. C6, C7 semantics.
