"""Edge-case and dtype gates for mtp.py (CPU). Review R-T12. block/rope/gsa are not in this repo: tests/gates/_stubs.py supplies stand-ins when missing."""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import pytest, torch
import _stubs; _stubs.install()
from v5.model import gsa as _gsa
from v5.model.mtp import MTP, MTPBlock, SlidingWindowGQA
from v5.model.norms import RMSNorm, set_norm_eps

D, B, T, ND = 32, 2, 40, 3
KW = dict(d_ffn=64, n_heads=4, n_kv_heads=2, head_dim=8)


def mk(window=8, n=ND, **kw):
    torch.manual_seed(0); return MTP(D, n, window=window, **KW, **kw).eval()


def inputs(T=T, B=B, n=ND):
    torch.manual_seed(1); return torch.randn(B, T, D), torch.randn(B, T + n, D)


def with_sdpa(flag, f):
    old = _stubs.USE_SDPA[0]; _stubs.USE_SDPA[0] = flag
    try: return f()
    finally: _stubs.USE_SDPA[0] = old


def test_shapes_and_depth_count():
    m = mk(); h, e = inputs(); outs = m(h, e)
    assert len(outs) == ND and all(o.shape == (B, T, D) for o in outs)
    assert mk(n=0)(h, e) == []


def test_emb_too_short_raises():
    m = mk(); h, e = inputs()
    with pytest.raises(ValueError): m(h, e[:, :T + ND - 1])
    m(h, e[:, :T + ND])                                       # exactly enough is fine
    m(h, e)                                                   # more than enough is fine (extra positions ignored)


def test_depth_j_reads_embedding_of_x_t_plus_j():
    """changing emb position p must change depth-j output at t = p - j (j = 1..3) and NOT earlier ones; depth 1 output at t = p-1 only through emb[p]."""
    m = mk(window=64); h, e = inputs(); base = m(h, e); p = 20
    e2 = e.clone(); e2[:, p] += 3.0; new = m(h, e2)
    d1 = (base[0] - new[0]).abs().amax(-1)[0]
    assert d1[p - 1] > 1e-5 and d1[:p - 1].max() < 1e-6        # depth 1: first affected position is t = p-1 (causal window afterwards)
    d3 = (base[2] - new[2]).abs().amax(-1)[0]
    assert d3[:p - 3].max() < 1e-6 and d3[p - 3] > 1e-6        # depth 3 sees emb[p] at t = p-3 already via depths 1 and 2


def test_attention_is_causal_and_limited_to_window():
    att = mk(window=8).block.attn; torch.manual_seed(2); x = torch.randn(1, T, D)
    y0 = att(x); x2 = x.clone(); x2[0, 0] += 5; y1 = att(x2)
    assert [t for t in range(T) if (y0[0, t] - y1[0, t]).abs().max() > 1e-6] == list(range(8))      # window 8: positions 0..7 see token 0
    x3 = x.clone(); x3[0, 30] += 5; y2 = att(x3)
    assert (y0[0, :30] - y2[0, :30]).abs().max() < 1e-6                                                   # never looks at the future


def test_documents_are_isolated():
    att = mk(window=64).block.attn; torch.manual_seed(2); x = torch.randn(1, T, D); doc = torch.zeros(1, T, dtype=torch.long); doc[:, 20:] = 1
    y0 = att(x, None, doc); x2 = x.clone(); x2[0, 19] += 5; y1 = att(x2, None, doc)
    assert [t for t in range(T) if (y0[0, t] - y1[0, t]).abs().max() > 1e-6] == [19]


def test_padding_keys_are_ignored():
    att = mk(window=64).block.attn; torch.manual_seed(2); x = torch.randn(1, T, D); am = torch.ones(1, T, dtype=torch.bool); am[0, :5] = False
    y0 = att(x, am); x2 = x.clone(); x2[0, :5] += 5; y1 = att(x2, am)
    assert (y0[0, 5:] - y1[0, 5:]).abs().max() < 1e-6


def test_sdpa_and_fallback_agree_on_valid_rows():
    """Known inconsistency (review R-T12, NOT asserted): a fully masked query row (padding query) attends to itself in the SDPA branch and gets 0 attention output in the einsum
    fallback; the two differ by ~5e-2 on those rows. They never feed a valid row (padding keys are masked), so only valid rows are compared."""
    m = mk(window=8); h, e = inputs(); am = torch.ones(B, T, dtype=torch.bool); am[0, :5] = False; doc = torch.zeros(B, T, dtype=torch.long); doc[:, 20:] = 1
    a = with_sdpa(True, lambda: m(h, e, am, doc)); b = with_sdpa(False, lambda: m(h, e, am, doc))
    valid = am[..., None]
    assert max(float(((x - y).abs() * valid).max()) for x, y in zip(a, b)) < 1e-5
    assert all(torch.isfinite(x).all() for x in a + b)


def test_block_boundary_matches_single_block():
    h, e = inputs(); m = mk(window=8)
    old = SlidingWindowGQA.block_q
    try:
        SlidingWindowGQA.block_q = 16; a = with_sdpa(False, lambda: m(h, e)); SlidingWindowGQA.block_q = 7; c = with_sdpa(False, lambda: m(h, e))
        SlidingWindowGQA.block_q = 1024; b = with_sdpa(False, lambda: m(h, e))
    finally:
        SlidingWindowGQA.block_q = old
    assert all(torch.allclose(x, y, atol=1e-6) for x, y in zip(a, b)) and all(torch.allclose(x, y, atol=1e-6) for x, y in zip(c, b))


@pytest.mark.parametrize("flag", [True, False])
def test_length_one_and_empty(flag):
    m = mk(); h, e = inputs()
    assert all(o.shape == (B, 1, D) for o in with_sdpa(flag, lambda: m(h[:, :1], e[:, :1 + ND])))
    assert all(o.shape == (B, 0, D) for o in with_sdpa(flag, lambda: m(h[:, :0], e[:, :ND])))     # was ValueError: range() arg 3 must not be zero


def test_shared_block_every_param_gets_gradient_and_depth_sum():
    m = mk().train(); h, e = inputs(); outs = m(h, e); sum(o.pow(2).sum() for o in outs).backward()
    assert [n for n, p in m.named_parameters() if p.grad is None or p.grad.abs().sum() == 0] == []
    assert len({id(p) for p in m.parameters()}) == len(list(m.parameters())) and len(m.block.attn.q_proj.weight.shape) == 2
    n_block = sum(p.numel() for p in MTPBlock(D, **KW, window=8).parameters()); assert sum(p.numel() for p in m.parameters()) == n_block   # ONE block for all depths


def test_only_depth_k_loss_still_trains_shared_block():
    m = mk().train(); h, e = inputs(); outs = m(h, e); outs[0].pow(2).sum().backward()
    assert m.block.attn.q_proj.weight.grad.abs().sum() > 0


def test_zero_init_output_projection_switch():
    m = MTP(D, 2, window=8, out_proj_std=0.0, down_std=0.0, **KW)
    assert m.block.attn.o_proj.weight.abs().sum() == 0                          # (the FFN down projection belongs to v5.model.block, not in this repo)


def test_dtypes_bf16_model_and_norm_eps():
    m = mk().bfloat16(); h, e = inputs(); outs = m(h.bfloat16(), e.bfloat16())
    assert all(o.dtype == torch.bfloat16 and torch.isfinite(o).all() for o in outs)
    assert set_norm_eps(m, 1e-12) == 4 and all(n.eps == 1e-12 for n in m.modules() if isinstance(n, RMSNorm))


def test_bf16_close_to_fp32():
    m = mk(); h, e = inputs(); ref = m(h, e); mb = mk().bfloat16(); mb.load_state_dict(m.state_dict()); out = mb(h.bfloat16(), e.bfloat16())
    for a, b in zip(ref, out): assert (a - b.float()).norm() / a.norm() < 0.05


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_sdpa_matches_fallback_valid_rows():
    m = mk(window=16).cuda(); h, e = [x.cuda() for x in inputs()]; am = torch.ones(B, T, dtype=torch.bool, device="cuda"); am[0, :3] = False
    with torch.autocast("cuda", dtype=torch.bfloat16):
        a = with_sdpa(True, lambda: m(h, e, am)); b = with_sdpa(False, lambda: m(h, e, am))
    valid = am[..., None]
    for x, y in zip(a, b): assert ((x.float() - y.float()).abs() * valid).max() < 0.05


if __name__ == "__main__":
    sys.exit(pytest.main(["-q", __file__]))
