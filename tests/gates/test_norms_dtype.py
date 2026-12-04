"""Dtype gates for norms.py (CPU). Review R-T12: fp64 input stays fp64, single rounding in bf16/fp16, eps 1e-12 representable, output dtype == input dtype."""
import torch
from v5.model.norms import RMSNorm, RMSNormSwishGate, set_norm_eps, set_rn_eps, RN_EPS


def _ref(x, w, eps):
    xd = x.double()
    return xd * torch.rsqrt(xd.pow(2).mean(-1, keepdim=True) + eps) * w.double()


def test_fp32_matches_fp64_reference():
    torch.manual_seed(0); n = RMSNorm(64); n.weight.data.uniform_(0.5, 1.5); x = torch.randn(7, 64)
    assert (n(x).double() - _ref(x, n.weight, n.eps)).abs().max() < 1e-6


def test_fp64_input_is_not_narrowed_to_fp32():
    torch.manual_seed(0); n = RMSNorm(64).double(); x = torch.randn(7, 64, dtype=torch.float64)
    y = n(x); assert y.dtype == torch.float64
    assert (y - _ref(x, n.weight, n.eps)).abs().max() < 1e-14          # was 1.7e-7 (fp32 statistics)


def test_output_dtype_equals_input_dtype_even_with_fp32_gain():
    for dt in (torch.bfloat16, torch.float16, torch.float32):
        n = RMSNorm(16); assert n.weight.dtype == torch.float32          # fp32 gain, low-precision activation
        assert n(torch.randn(3, 16).to(dt)).dtype == dt


def test_bf16_single_rounding():
    """result == fp32 math rounded ONCE to bf16 (the old code rounded the normalised value, then the product)."""
    torch.manual_seed(0); n = RMSNorm(512); n.weight.data.uniform_(0.5, 1.5); x = torch.randn(64, 512).bfloat16()
    xf = x.float(); once = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + n.eps) * n.weight).bfloat16()
    assert torch.equal(n(x), once)


def test_bf16_error_vs_fp64_is_half_ulp():
    torch.manual_seed(0); n = RMSNorm(1024); n.weight.data.uniform_(0.5, 1.5); x = torch.randn(256, 1024).bfloat16()
    y = n(x).double(); ref = _ref(x, n.weight, n.eps)
    rel = ((y - ref).abs() / ref.abs().clamp_min(1e-3)).max()
    assert rel <= 2 ** -8 * 1.01, float(rel)                              # bf16 has 8 bits: <= half ulp = 2^-8 relative


def test_eps_1e12_is_representable_and_zero_row_is_zero():
    n = RMSNorm(8, eps=1e-12)
    for dt in (torch.bfloat16, torch.float16):
        y = n(torch.zeros(2, 8, dtype=dt)); assert torch.equal(y, torch.zeros_like(y)) and torch.isfinite(y).all()
    tiny = torch.full((1, 8), 1e-4, dtype=torch.bfloat16)                 # rms 1e-4: eps 1e-12 must not dominate (1e-6 would: 1e-8 vs 1e-6)
    assert (n(tiny).float() - 1.0).abs().max() < 1e-2
    assert (RMSNorm(8, eps=1e-6)(tiny).float() - 1.0).abs().max() > 0.4   # documents why eps 1e-6 matters at small scale


def test_fp16_large_values_do_not_overflow():
    y = RMSNorm(8)(torch.full((1, 8), 3e4, dtype=torch.float16))          # x^2 = 9e8 overflows fp16, fine in fp32
    assert torch.isfinite(y).all() and (y.float() - 1).abs().max() < 1e-2


def test_empty_and_length_one():
    n = RMSNorm(4); assert n(torch.zeros(0, 4)).shape == (0, 4) and n(torch.zeros(2, 0, 4)).shape == (2, 0, 4)
    assert n(torch.ones(1, 4)).shape == (1, 4)


def test_gradients_flow_to_input_and_gain():
    n = RMSNorm(8); x = torch.randn(3, 8, requires_grad=True); n(x).pow(2).sum().backward()
    assert x.grad.abs().sum() > 0 and n.weight.grad.abs().sum() > 0


def test_set_norm_eps_counts_and_sets():
    m = torch.nn.Sequential(RMSNorm(4), torch.nn.LayerNorm(4), RMSNormSwishGate(4), torch.nn.Linear(4, 4))
    assert set_norm_eps(m, 1e-12) == 3 and m[0].eps == 1e-12 and m[2].norm.eps == 1e-12


def test_swish_gate_dtype_promotion_is_documented():
    """g fp32 with x bf16 PROMOTES the output to fp32 (RMSNorm keeps x dtype, the product does not). Pin the behaviour."""
    g = RMSNormSwishGate(8); out = g(torch.randn(2, 8).bfloat16(), torch.randn(2, 8))
    assert out.dtype == torch.float32


def test_rn_eps_global_roundtrip():
    old = RN_EPS[0]
    try:
        set_rn_eps(1e-12); assert RN_EPS[0] == 1e-12
        set_rn_eps(None); assert RN_EPS[0] is None
    finally:
        RN_EPS[0] = old


if __name__ == "__main__":
    import sys
    fails = 0
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            try: f(); print("pass", k)
            except Exception as e: fails += 1; print("FAIL", k, repr(e))
    print("NORMS_PASS" if not fails else "NORMS_FAIL"); sys.exit(1 if fails else 0)
