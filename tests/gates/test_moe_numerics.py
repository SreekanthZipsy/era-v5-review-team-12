"""Numerics gates for the bf16 routing-weight multiply in moe.py (PR 2). Review R-T12: the routing weight is applied in fp32 inside combine_rows."""
import torch, pytest
import v5.model.moe as M


def test_combine_rows_equals_old_formula_bitwise_and_fp32_weights_are_exact():
    torch.manual_seed(0); N, K, d = 64, 4, 24
    order = torch.randint(0, 8, (N * K,)).argsort(stable=True)
    for dt in (torch.float32, torch.bfloat16):
        ye = torch.randn(N * K, d).to(dt)
        inv = torch.empty_like(order); inv[order] = torch.arange(N * K)
        old = ye.float()[inv].view(N, K, d).sum(1)
        assert torch.equal(M.combine_rows(ye, order, N, K), old)
        w = torch.softmax(torch.randn(N, K), -1)
        got = M.combine_rows(ye, order, N, K, w)
        exact = (ye.double()[inv].view(N, K, d) * w.double()[..., None]).sum(1)
        assert (got.double() - exact).abs().max() < 1e-5

def test_routing_weight_is_not_rounded_to_bf16():
    """grouped path under bf16 autocast: result must match an fp64 reference computed from the bf16-rounded expert outputs to ~fp32, not to bf16 precision of w."""
    torch.manual_seed(0); N, K, d = 256, 8, 64
    order = torch.randint(0, 16, (N * K,)).argsort(stable=True); ye = torch.randn(N * K, d).bfloat16(); w = torch.softmax(torch.randn(N, K), -1)
    inv = torch.empty_like(order); inv[order] = torch.arange(N * K)
    exact = (ye.double()[inv].view(N, K, d) * w.double()[..., None]).sum(1)
    new = M.combine_rows(ye, order, N, K, w).double(); oldstyle = M.combine_rows((ye.view(N * K, d)[inv] * w.reshape(-1, 1).bfloat16()), torch.arange(N * K), N, K).double()
    assert (new - exact).norm() / exact.norm() < 1e-6 and (oldstyle - exact).norm() / exact.norm() > 1e-4

@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_combine_is_bitwise_deterministic_under_deterministic_algorithms():
    torch.use_deterministic_algorithms(True)
    try:
        N, K, d = 2048, 8, 256; order = torch.randint(0, 32, (N * K,), device="cuda").argsort(stable=True)
        ye = torch.randn(N * K, d, device="cuda", dtype=torch.bfloat16, requires_grad=True); w = torch.softmax(torch.randn(N, K, device="cuda"), -1)
        runs = []
        for _ in range(3):
            o = M.combine_rows(ye, order, N, K, w); g, = torch.autograd.grad(o, ye, torch.ones_like(o)); runs.append((o, g))
        assert all(torch.equal(runs[0][0], r[0]) and torch.equal(runs[0][1], r[1]) for r in runs)
    finally:
        torch.use_deterministic_algorithms(False)
