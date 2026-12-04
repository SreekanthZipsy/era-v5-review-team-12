"""Tests for the optional MoEConfig.center_bias (PR 3). Default OFF, so existing behaviour is unchanged.
The sign rule of update_balance is not zero-mean, so without centring logit_bias drifts; with centring the mean is removed after each update.
Top-k is shift invariant, so routing should match. Tests check routing over a whole trajectory in a simulation (not a real training run)."""
import torch
from v5.model.moe import MoEConfig, MoERouter


def make(center, **kw):
    base = dict(d_model=32, num_experts=96, top_k=8, center_bias=center)
    base.update(kw)
    return MoERouter(MoEConfig(**base)).train()


def test_default_is_off():
    assert MoEConfig().center_bias is False


def test_default_leaves_bias_mean_drifting_after_one_update():
    r = MoERouter(MoEConfig(d_model=8, num_experts=8, top_k=2)).train()
    r._acc_load.copy_(torch.tensor([100.] + [0.] * 7, dtype=torch.float64)); r._acc_assign.fill_(100.)
    r.update_balance(); lr = r.cfg.bias_update_rate
    assert abs(float(r.logit_bias.mean()) - 0.75 * lr) < 1e-9          # sign rule: 7 up, 1 down -> mean 0.75 lr


def test_centred_bias_has_zero_mean_after_update():
    r = MoERouter(MoEConfig(d_model=8, num_experts=8, top_k=2, center_bias=True)).train()
    r._acc_load.copy_(torch.tensor([100.] + [0.] * 7, dtype=torch.float64)); r._acc_assign.fill_(100.)
    r.update_balance()
    assert abs(float(r.logit_bias.mean())) < 1e-9


def test_drift_without_centring_and_none_with_centring():
    res = {}
    for center in (False, True):
        torch.manual_seed(0); r = make(center)
        for _ in range(600):
            r(torch.randn(1, 256, 32)); r.update_balance()
        res[center] = float(r.logit_bias.mean().abs())
    assert res[False] > 1e-3 and res[True] < 1e-6, res


def test_routing_identical_over_trajectory():
    """Same inputs, centring on vs off: the selected experts match at every step (the shift does not change top-k)."""
    torch.manual_seed(0); off, on = make(False), make(True)
    on.load_state_dict(off.state_dict())
    for step in range(200):
        x = torch.randn(1, 128, 32)
        i_off, _, _ = off(x); i_on, _, _ = on(x)
        assert torch.equal(i_off.sort(-1).values, i_on.sort(-1).values), f"routing differs at step {step}"
        off.update_balance(); on.update_balance()


def test_centring_keeps_routing_for_a_fixed_shift():
    torch.manual_seed(0); r = make(False, num_experts=32, top_k=4); x = torch.randn(2, 50, 32)
    r.logit_bias.copy_(torch.randn(32) * 0.01 + 0.5); i0, _, _ = r(x)
    r.logit_bias -= r.logit_bias.mean(); i1, _, _ = r(x)
    assert torch.equal(i0.sort(-1).values, i1.sort(-1).values)


def test_tiered_controller_with_centring_runs_and_is_centred():
    r = make(True, tiered_controller=True)
    for _ in range(50):
        r(torch.randn(1, 128, 32)); r.update_balance()
    assert abs(float(r.logit_bias.mean())) < 1e-6 and torch.isfinite(r.logit_bias).all()


def test_state_dict_has_logit_bias_either_way():
    for center in (False, True):
        assert "logit_bias" in MoERouter(MoEConfig(d_model=8, num_experts=8, top_k=2, center_bias=center)).state_dict()
