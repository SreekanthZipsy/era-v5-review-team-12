# Team 12 review, PR 2: bf16 numerics (routing-weight multiply, RMSNorm gain order and fp64 fix, MoE combine)

Base: `main`. Environment: conda `erav5`, torch 2.14.0+cu126, NVIDIA A10G. No push and no PR were made by the agent.

Scope: three numerics changes only. The correctness fixes are in PR 1 (`REVIEW_TEAM12_FINDINGS.md`). The stable-argsort change from the first version was dropped: no difference could be shown on CPU or CUDA.

## Before / after on normal input

Script: `tests/bench/numerics_before_after.py` (run from the repo root: `PYTHONPATH=. python tests/bench/numerics_before_after.py`).

Input: `randn` expert outputs (bf16), softmax routing weights over K=8, `randn` RMSNorm input [2048, 4096] with gain U[0.5, 1.5], fp64 reference. "Before" is the code on `main`, reproduced inline in the script.

| Quantity | Before (main) | After (PR 2) |
|---|---|---|
| Routed output, combine result (fp32), relative error vs fp64 | 2.34e-03 | 6.03e-08 |
| Routed output after the final bf16 cast, relative error | 2.87e-03 | 1.66e-03 |
| RMSNorm bf16, mean abs error vs fp64 | 0.00188 | 0.00113 |
| RMSNorm bf16, max abs error vs fp64 | 0.0442 | 0.0156 |
| RMSNorm fp64 input, max abs error | 2.5e-07 | 0 |
| RMSNorm fp32 input, output bit-identical | - | True |
| RMSNorm bf16 [16384, 4096], fwd+bwd (ms, A10G) | 17.8 | 20.0 |
| RMSNorm bf16 [16384, 4096], retained for backward (MB, A10G) | 512 | 640 |
| Routing combine, layer path (N=16384, K=8, d=1024, bf16), fwd (ms, A10G) | 6.22 | 4.01 |
| Routing combine, layer path, fwd+bwd (ms, A10G) | 18.87 | 13.66 |

Reading the table:

- The routed-output error drops by about 40,000x before the final cast, but the layer output is bf16. After the cast the gain is smaller (2.9e-3 to 1.7e-3), because the final rounding dominates. Say so when reporting it.
- The RMSNorm trade-off is real: about 11% slower and 25% more retained memory for bf16 input. fp32 input is unchanged.
- The combine speedup is only for the layer path (6.22 to 4.01 ms forward). An earlier figure of 2.8x compared the no-weight variant and is not the layer speedup.

## Changes

1. **Routing-weight multiply in fp32** (`v5/model/moe.py`, `combine_rows` and `_routed`, `_routed_grouped`).
   Before: `ye * w.to(bf16)` rounds the routing weight to bf16 and then rounds the product again (about 2.3e-3 relative error). After: the weight is applied in fp32 inside `combine_rows(..., w)`.
2. **Combine without the fp32 copy** (`combine_rows` with `w=None`): the gather is done in the activation dtype and the sum accumulates in fp32. This is bitwise identical to the old `ye.float()[inv].view(...).sum(1)` (tested), and it avoids a [N*K, d] fp32 copy (peak extra memory 1025 MB to 321 MB in the component benchmark, bf16, N=16384, d=1024). It is in the same function as change 1, so it is reviewed here.
3. **RMSNorm: fp64 input keeps fp64** (`v5/model/norms.py`): the compute dtype is `promote_types(x.dtype, fp32)`. Before, fp64 input was narrowed to fp32 statistics.
4. **RMSNorm: gain applied once, one rounding** (`v5/model/norms.py`): the gain is multiplied in the compute dtype and the result is cast once. Before, the normalised value was cast to the input dtype and then multiplied (two roundings).

Not in this PR:

- Stable argsort (dropped: no difference found).
- The router-bias cast table (in PR 1's findings file, synthetic data only).

## Tests

- `tests/gates/test_norms_dtype.py` (12): fp32 matches fp64 reference, fp64 stays fp64, output dtype equals input dtype with an fp32 gain, bf16 single rounding (exact), bf16 error at most half an ulp, eps 1e-12 representable, fp16 large values do not overflow, empty and length-one shapes, gradients flow, `set_norm_eps`, swish gate dtype promotion, `RN_EPS` round trip.
- `tests/gates/test_moe_numerics.py` (3): combine without weight equals the old formula bitwise (fp32 and bf16); the weight is not rounded to bf16 (relative error below 1e-6 against fp64); CUDA combine is bitwise deterministic under `use_deterministic_algorithms` (skipped without a GPU).

Result on this box: **15 passed** (`PYTHONPATH=. python -m pytest -q tests/gates --ignore=tests/gates/test_embedding_head_parity.py`).

## Open questions for maintainers

1. Keep the RMSNorm single-rounding change given +11% time and +25% retained memory in bf16 (the reversible stack is memory-sensitive)? The alternative is to keep only the fp64 fix, or to fuse the gain in the planned Triton RMSNorm kernel.
2. The routed output is bf16 at the end of the layer, so the routing-weight fix gives a smaller gain than the combine-level numbers suggest. Is the extra precision worth the change on its own?
3. The Triton grouped-GEMM kernel is not in the repo. `combine_rows(..., w)` has the same signature as before for `w=None`, but the layer call site now passes `w`. Check it against the kernel.
