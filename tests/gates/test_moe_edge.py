"""Edge-case and dtype gates for moe.py (CPU; CUDA parts skip without a GPU). Review R-T12.
Covers: empty input, length one, K == E, top_k > E, keep mask all False, grouped vs torch path, aux-gradient injection, buffer dtypes under model.to(bf16/fp16),
bias drift / centering, routing-weight precision, deterministic combine, two-process (gloo) bias update."""
import copy, os, sys, tempfile
import pytest, torch
import v5.model.moe as M
from v5.model.moe import MoEConfig, MoEFFN, MoERouter


def cfg(**kw):
    base = dict(d_model=32, d_hidden=16, d_shared_hidden=16, num_experts=8, top_k=2)
    base.update(kw); return MoEConfig(**base)


@pytest.mark.parametrize("shape", [(1, 0, 32), (0, 4, 32), (0, 0, 32)])
@pytest.mark.parametrize("disp", ["grouped", "torch"])
@pytest.mark.parametrize("training", [True, False])
def test_empty_input(shape, disp, training):
    m = MoEFFN(cfg(dispatch=disp)).train(training)
    y, aux = m(torch.randn(*shape)); assert y.shape == shape and torch.isfinite(aux)         # was ZeroDivisionError (T=0) / NaN aux (B=0)


def test_length_one_and_K_equals_E():
    torch.manual_seed(0)
    for K in (1, 8):
        m = MoEFFN(cfg(top_k=K)).train(); x = torch.randn(1, 1, 32, requires_grad=True)
        y, aux = m(x); y.sum().backward()
        assert y.shape == (1, 1, 32) and torch.isfinite(y).all() and x.grad is not None
        idx, w, _ = m.router(x); assert torch.allclose(w.sum(-1), torch.ones(1, 1)) and idx.shape == (1, 1, K)
    # K == E: every token goes to every expert, so the balance loss is exactly weight * 1 (f_i = 1, sum P_i = 1)
    m = MoEFFN(cfg(top_k=8)); _, _, aux = m.router(torch.randn(2, 5, 32)); assert abs(float(aux) - m.cfg.balance_loss_weight) < 1e-9


def test_top_k_larger_than_experts_is_rejected_at_construction():
    with pytest.raises(ValueError): MoERouter(cfg(top_k=9))
    with pytest.raises(ValueError): MoERouter(cfg(top_k=0))


def test_keep_mask_all_false_and_partial():
    torch.manual_seed(0); r = MoERouter(cfg()).train(); x = torch.randn(2, 6, 32)
    _, _, aux = r(x, torch.zeros(2, 6, dtype=torch.bool)); assert float(aux) == 0.0 and float(r._acc_assign) == 0.0
    keep = torch.ones(2, 6, dtype=torch.bool); keep[:, 3:] = False
    r._acc_load.zero_(); r._acc_assign.zero_(); r(x, keep)
    assert float(r._acc_assign) == 2 * 3 * 2 and float(r._acc_load.sum()) == 2 * 3 * 2          # only kept tokens are counted (B*kept*K)


def test_topk_weights_sum_to_one_unbiased_and_bias_changes_selection_only():
    torch.manual_seed(0); r = MoERouter(cfg()); x = torch.randn(2, 9, 32)
    i0, w0, _ = r(x); r.logit_bias.copy_(torch.arange(8).float()); i1, w1, _ = r(x)
    assert torch.allclose(w0.sum(-1), torch.ones(2, 9)) and torch.allclose(w1.sum(-1), torch.ones(2, 9))
    assert set(i1.unique().tolist()) == {6, 7}                      # a large bias dominates the selection ...
    scores = torch.sigmoid(x @ r.gate.weight.t()); sel = scores.gather(-1, i1)
    assert torch.allclose(w1, sel / sel.sum(-1, keepdim=True), atol=1e-6)   # ... but the gate values are the UNBIASED scores


def test_grouped_equals_torch_path_forward_and_backward():
    torch.manual_seed(0); m = MoEFFN(cfg(num_experts=16, top_k=4)).train(); x = torch.randn(2, 40, 32)
    outs = {}
    for d in ("grouped", "torch"):
        m.cfg.dispatch = d; m.zero_grad(); xx = x.clone().requires_grad_(True); y, _ = m(xx); (y * torch.linspace(-1, 1, 32)).sum().backward()
        outs[d] = (y.detach(), xx.grad.clone(), m.W_down.grad.clone(), m.router.gate.weight.grad.clone())
    for a, b in zip(outs["grouped"], outs["torch"]): assert torch.allclose(a, b, atol=1e-5, rtol=1e-4)


def test_aux_loss_gradient_reaches_router_through_y_only():
    """R03 M2: the balance-loss gradient is injected into y, so it survives a reversible recompute. With y*0 the only router gradient is the aux one."""
    torch.manual_seed(0); m = MoEFFN(cfg(num_experts=16, top_k=4)).train(); x = torch.randn(2, 40, 32)
    y, aux = m(x); (y * 0).sum().backward()
    assert m.router.gate.weight.grad.abs().sum() > 0 and not aux.requires_grad
    m2 = MoEFFN(cfg(num_experts=16, top_k=4, balance_loss_weight=0.0)); m2.load_state_dict(m.state_dict())
    y, _ = m2(x); (y * 0).sum().backward(); assert m2.router.gate.weight.grad.abs().sum() == 0


def test_aux_grad_scale_is_applied():
    old = M.AUX_GRAD_SCALE[0]
    try:
        g = []
        for s in (1.0, 0.25):
            M.AUX_GRAD_SCALE[0] = s; torch.manual_seed(1); m = MoEFFN(cfg(num_experts=16, top_k=4)).train()
            torch.manual_seed(2); x = torch.randn(2, 40, 32); y, _ = m(x); (y * 0).sum().backward(); g.append(m.router.gate.weight.grad.clone())
        assert torch.allclose(g[1] * 4, g[0], rtol=1e-4)
    finally:
        M.AUX_GRAD_SCALE[0] = old


def test_eval_returns_zero_aux_and_does_not_count():
    r = MoERouter(cfg()).eval(); _, _, aux = r(torch.randn(2, 5, 32)); assert float(aux) == 0.0 and float(r._acc_assign) == 0.0


def test_recompute_context_does_not_double_count():
    r = MoERouter(cfg()).train(); x = torch.randn(2, 5, 32)
    r(x); once = float(r._acc_assign)
    with M.recompute_context(): r(x)
    assert float(r._acc_assign) == once


@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float16])
def test_buffers_keep_their_dtype_under_model_to(dt):
    m = MoEFFN(cfg()).to(dt)
    assert m.router.logit_bias.dtype == torch.float32 and m.router._ema_usage.dtype == torch.float32
    assert m.router._acc_load.dtype == torch.float64 and m.router._acc_assign.dtype == torch.float64
    assert m.W_gate.dtype == dt


def test_update_balance_step_is_exact_in_fp32_and_sign_rule():
    r = MoERouter(cfg(center_bias=False)).train()
    r._acc_load.copy_(torch.tensor([100., 0, 0, 0, 0, 0, 0, 0], dtype=torch.float64)); r._acc_assign.fill_(100.)
    r.update_balance(); lr = r.cfg.bias_update_rate
    assert torch.allclose(r.logit_bias, torch.tensor([-lr] + [lr] * 7)) and float(r._acc_assign) == 0.0
    r2 = MoERouter(cfg(center_bias=False)); r2.update_balance()                      # no assignments: no change
    assert torch.equal(r2.logit_bias, torch.zeros(8))


def test_bias_does_not_drift_with_centering():
    """Without centering the sign rule is not zero-mean: the bias mean drifts (measured 0.34 after 5000 steps at E=96); the tiered option drifts by 37 in 3000 steps."""
    res = {}
    for center in (False, True):
        torch.manual_seed(0); r = MoERouter(MoEConfig(d_model=32, num_experts=96, top_k=8, center_bias=center)).train()
        for _ in range(600): r(torch.randn(1, 256, 32)); r.update_balance()
        res[center] = float(r.logit_bias.mean().abs())
    assert res[False] > 1e-3 and res[True] < 1e-6, res


def test_centering_does_not_change_routing():
    torch.manual_seed(0); r = MoERouter(cfg(num_experts=32, top_k=4)); x = torch.randn(2, 50, 32)
    r.logit_bias.copy_(torch.randn(32) * 0.01 + 0.5); i0, _, _ = r(x)
    r.logit_bias -= r.logit_bias.mean(); i1, _, _ = r(x)
    assert torch.equal(i0.sort(-1).values, i1.sort(-1).values)


def test_tiered_controller_runs_and_is_centred():
    r = MoERouter(MoEConfig(d_model=32, num_experts=96, top_k=8, tiered_controller=True)).train()
    for _ in range(50): r(torch.randn(1, 128, 32)); r.update_balance()
    assert abs(float(r.logit_bias.mean())) < 1e-6 and torch.isfinite(r._ema_usage).all()


def test_router_matmul_is_fp32_under_bf16_autocast_and_bf16_input():
    torch.manual_seed(0); r = MoERouter(cfg(num_experts=32, top_k=4)); x = torch.randn(2, 30, 32)
    i_ref, w_ref, _ = r(x)
    with torch.autocast("cpu", dtype=torch.bfloat16): i_ac, w_ac, _ = r(x)
    assert w_ac.dtype == torch.float32 and torch.equal(i_ref, i_ac) and torch.equal(w_ref, w_ac)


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


def test_dispatch_rows_roundtrip():
    torch.manual_seed(0); N, K, d = 10, 3, 5; x = torch.randn(N, d); order = torch.randperm(N * K)
    out = M.dispatch_rows(x, K, order); assert torch.equal(out, x.repeat_interleave(K, 0)[order])
    assert M.dispatch_rows(x, K, order, torch.float64).dtype == torch.float64


def test_moe_checkpoint_matches_plain_forward_and_counts_once():
    torch.manual_seed(0); m = MoEFFN(cfg(num_experts=16, top_k=4)).train(); x = torch.randn(2, 20, 32, requires_grad=True)
    y0, _ = m(x); m.router._acc_assign.zero_()
    y1, _ = M.moe_checkpoint(m, x); y1.sum().backward()
    assert torch.allclose(y0, y1, atol=1e-6) and float(m.router._acc_assign) == 2 * 20 * 4          # recompute in backward did not count again


def test_ddp_ignore_names_cover_all_accumulators():
    names = M.moe_ddp_ignore_names(MoEFFN(cfg())); assert {"router.logit_bias", "router._acc_load", "router._acc_assign", "router._ema_usage"} <= set(names)


def test_state_dict_roundtrip_keeps_logit_bias():
    """the 'router-bias drop in serving' hazard: logit_bias MUST be in the state_dict and survive a roundtrip bit for bit; the accumulators must not."""
    torch.manual_seed(0); a = MoEFFN(cfg()); a.router.logit_bias.copy_(torch.randn(8) * 0.01)
    sd = a.state_dict(); assert "router.logit_bias" in sd and not any("_acc_" in k for k in sd)
    b = MoEFFN(cfg()); b.load_state_dict(sd); assert torch.equal(a.router.logit_bias, b.router.logit_bias)
    x = torch.randn(2, 10, 32); assert torch.equal(a.router(x)[0], b.router(x)[0])


def _worker(rank, world, path, q):
    import torch.distributed as dist
    dist.init_process_group("gloo", init_method=f"file://{path}", rank=rank, world_size=world)
    torch.manual_seed(0); r = MoERouter(MoEConfig(d_model=32, num_experts=16, top_k=2)).train()      # same weights on both ranks
    torch.manual_seed(100 + rank); r(torch.randn(1, 64, 32))                                              # different data per rank
    try: r.update_balance(); raised = False
    except RuntimeError: raised = True                                                                    # world > 1 without all_reduce must raise
    r.update_balance(all_reduce=lambda t: (dist.all_reduce(t), t)[1])
    q.put((rank, raised, r.logit_bias.clone()))
    dist.destroy_process_group()


def test_two_process_bias_update_identical_on_both_ranks():
    import torch.multiprocessing as mp
    ctx = mp.get_context("spawn"); q = ctx.Queue(); path = tempfile.mktemp()
    ps = [ctx.Process(target=_worker, args=(i, 2, path, q)) for i in range(2)]
    [p.start() for p in ps]; res = sorted([q.get(timeout=120) for _ in range(2)], key=lambda t: t[0]); [p.join(30) for p in ps]
    assert res[0][1] and res[1][1] and torch.equal(res[0][2], res[1][2]) and res[0][2].abs().sum() > 0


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


if __name__ == "__main__":
    sys.exit(pytest.main(["-q", __file__]))
