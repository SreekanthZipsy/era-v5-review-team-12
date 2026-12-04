"""Edge-case and dtype gates for embedding_head.py (CPU). Review R-T12: empty input, length one, the largest id, bf16/fp16 model, bad tables, a second process."""
import os, subprocess, sys
import numpy as np, pytest, torch
from v5.model.embedding_head import KASCodec, KASHead, KASInput, checked_rows, init_unigram_from_counts, MAX_POS

V, W = 50, 32


def table(V=V, seed=0):
    rng = np.random.default_rng(seed); L = rng.integers(1, 33, V); L[0] = 1; L[-1] = 32
    rows = np.zeros((V, 32), np.uint8)
    for i, l in enumerate(L): rows[i, :l] = rng.integers(0, 256, l)
    return torch.from_numpy(rows), torch.from_numpy(L)


def build(seed=0, dropout=0.0):
    rows, lens = table(); torch.manual_seed(seed); codec = KASCodec.onehot8192()
    return rows, lens, codec, KASInput(rows, lens, W, codec), KASHead(rows, lens, W, codec, tok_dropout=dropout)


def test_empty_ids_and_empty_hidden():
    _, _, _, inp, head = build()
    assert inp(torch.zeros(0, dtype=torch.long)).shape == (0, W) and inp(torch.zeros(2, 0, dtype=torch.long)).shape == (2, 0, W)
    assert head(torch.zeros(0, W)).shape == (0, V) and head(torch.zeros(2, 0, W)).shape == (2, 0, V)


def test_scalar_and_single_token_and_largest_id_match_dense_reference():
    rows, lens, codec, inp, head = build()
    for i in (0, V - 1):                                        # shortest (len 1) and longest (len 32) token, first and LARGEST id
        e = inp(torch.tensor([i])); ref = codec.codes(rows[i:i + 1], lens[i:i + 1]).float() @ inp.projection.weight.t()
        assert torch.allclose(e, ref, atol=1e-6)
    assert inp(torch.tensor(3)).shape == (W,)
    h = torch.randn(1, W); head.eval(); lg = head(h)
    pos = codec.positions(rows, lens).float().reshape(V, -1)
    ref = (h @ head.W_out) @ pos.t() * head.beta[lens] + head.unigram + (h @ head.tok_c.t()) @ head.tok_u.t()
    assert torch.allclose(lg, ref, atol=1e-5) and lg.shape == (1, V)


def test_out_of_range_id_raises_but_negative_id_wraps_silently():
    """KNOWN HAZARD (review R-T12): id == V raises, but id -1 silently aliases id V-1 (python indexing). On CUDA an id >= V is a device-side assert."""
    _, _, _, inp, _ = build()
    with pytest.raises(IndexError): inp(torch.tensor([V]))
    assert torch.equal(inp(torch.tensor([-1])), inp(torch.tensor([V - 1])))


def test_id_dtypes():
    _, _, _, inp, _ = build()
    assert torch.equal(inp(torch.tensor([1], dtype=torch.int32)), inp(torch.tensor([1])))
    with pytest.raises(IndexError): inp(torch.tensor([1.0]))


def test_bad_tables_rejected():
    rows, lens = table()
    bad = {"len0": (rows, torch.cat([torch.zeros(1, dtype=torch.long), lens[1:]])), "len33": (rows, torch.cat([torch.full((1,), 33), lens[1:]])),
           "float rows": (rows.float(), lens), "bool len": (rows, torch.ones(V, dtype=torch.bool)), "float len": (rows, lens.float()),
           "33 cols": (torch.zeros(V, 33, dtype=torch.uint8), lens), "len shape": (rows, lens[:-1])}
    for k, (r, l) in bad.items():
        with pytest.raises(ValueError): checked_rows(r, l)


def test_bytes_past_length_are_ignored():
    rows, lens, codec, inp, _ = build(); r2 = rows.clone(); r2[0, 5:] = 7
    i2 = KASInput(r2, lens, W, codec); i2.load_state_dict(inp.state_dict(), strict=False)
    assert torch.equal(i2(torch.tensor([0])), inp(torch.tensor([0])))


def test_narrow_table_P8():
    rows, lens = table(); r, l = rows[:, :8].clone(), lens.clamp(max=8); codec = KASCodec.onehot8192()
    inp, head = KASInput(r, l, W, codec), KASHead(r, l, W, codec, tok_dropout=0.0)
    assert inp(torch.tensor([1, 2])).shape == (2, W) and head(torch.randn(2, W)).shape == (2, V)


@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float16])
def test_low_precision_model_keeps_codec_and_scales_fp64_and_head_fp32(dt):
    rows, lens, codec, inp, head = build()
    torch.nn.ModuleDict({"i": inp, "h": head, "c": codec}).to(dt)
    assert codec.G.dtype == torch.float64 and codec.Phi.dtype == torch.float64 and head.scales.dtype == torch.float64
    assert inp(torch.tensor([1, 2])).dtype == dt
    out = head.eval()(torch.randn(3, W).to(dt)); assert out.dtype == torch.float32 and torch.isfinite(out).all()


def test_bf16_head_close_to_fp32_head():
    rows, lens, codec, inp, head = build(); head.eval(); h = torch.randn(8, W); ref = head(h)
    hb = KASHead(rows, lens, codec=codec, width=W, tok_dropout=0.0); hb.load_state_dict(head.state_dict()); hb.bfloat16().eval()
    out = hb(h.bfloat16()); assert (out - ref).norm() / ref.norm() < 0.02


def test_unigram_init_validation_and_value():
    _, _, _, _, head = build()
    with pytest.raises(ValueError): init_unigram_from_counts(head, torch.ones(V + 1))
    with pytest.raises(ValueError): init_unigram_from_counts(head, -torch.ones(V))
    init_unigram_from_counts(head, torch.zeros(V)); assert torch.equal(head.unigram, torch.zeros(V))       # all-zero counts: uniform, mean-subtracted -> 0
    c = torch.randint(0, 1000, (V,)); init_unigram_from_counts(head, c); assert abs(float(head.unigram.detach().mean())) < 1e-6 and head.unigram.dtype == torch.float32


def test_dropout_mask_is_inverted_and_one_per_step():
    _, _, _, _, head = build(dropout=0.05); head.train()
    with pytest.raises(RuntimeError): head(torch.randn(2, W))
    g = torch.Generator().manual_seed(0)
    with head.step(g):
        m = head._row_mask.clone(); assert set(m.unique().tolist()) <= {0.0, float(m.max())} and abs(float(m.max()) - 1 / 0.95) < 1e-6
        a = head(torch.ones(2, W)); b = head(torch.ones(2, W)); assert torch.equal(a, b)
    assert head._row_mask is None
    with head.step(torch.Generator().manual_seed(0)): assert torch.equal(head._row_mask, m)             # same generator seed -> same mask (resume)


def test_logit_guard_blocks_huge_autograd_logits():
    rows, lens, codec, _, _ = build(); head = KASHead(rows, lens, W, codec, tok_dropout=0.0, max_logit_bytes=1000)
    with pytest.raises(RuntimeError): head(torch.randn(100, W))
    with torch.no_grad(): head(torch.randn(100, W))


def test_codec_validation():
    with pytest.raises(ValueError): KASCodec(torch.eye(255), torch.eye(MAX_POS))
    with pytest.raises(ValueError): KASCodec(torch.eye(256), torch.eye(31))


SNIPPET = """
import torch, hashlib, numpy as np
from v5.model.embedding_head import *
rng = np.random.default_rng(0); L = rng.integers(1, 33, 50); rows = np.zeros((50, 32), np.uint8)
for i, l in enumerate(L): rows[i, :l] = rng.integers(0, 256, l)
rows, lens = torch.from_numpy(rows), torch.from_numpy(L); torch.manual_seed(7); c = KASCodec.onehot8192(); i = KASInput(rows, lens, 32, c); h = KASHead(rows, lens, 32, c, tok_dropout=0.0)
o = torch.cat([i(torch.arange(50)).flatten(), h.eval()(torch.ones(4, 32)).flatten()])
print(hashlib.sha256(o.detach().numpy().tobytes()).hexdigest())
"""


def test_second_process_gives_bitwise_identical_outputs():
    """same seed, fresh interpreter: same init and same forward, bit for bit (checkpoint-resume reproducibility)."""
    env = dict(os.environ, PYTHONPATH=os.getcwd()); r = [subprocess.run([sys.executable, "-c", SNIPPET], capture_output=True, text=True, env=env, timeout=300) for _ in range(2)]
    assert all(x.returncode == 0 for x in r), r[0].stderr
    assert r[0].stdout == r[1].stdout and len(r[0].stdout.strip()) == 64


if __name__ == "__main__":
    sys.exit(pytest.main(["-q", __file__]))
