"""Stand-ins for modules that are NOT part of this review repo (v5.model.block, v5.model.rope, v5.model.gsa), so that mtp.py can be imported and tested.
Interfaces are inferred from the call sites in mtp.py; used ONLY when the real module is missing. They are NOT the production modules."""
import importlib.util, sys, types
import torch
import torch.nn.functional as F
from torch import nn

USE_SDPA = [True]     # tests flip this to compare the SDPA branch with the einsum fallback of SlidingWindowGQA


class RotaryEmbedding(nn.Module):
    def __init__(self, dim, base=10000.0):
        super().__init__(); self.dim, self.base = dim, base

    def tables(self, T, device):
        inv = 1.0 / (self.base ** (torch.arange(0, self.dim, 2, device=device).float() / self.dim))
        f = torch.outer(torch.arange(T, device=device).float(), inv); return f.cos(), f.sin()

    def apply(self, x, cos, sin):                       # x [B, T, H, hd]
        x1, x2 = x[..., ::2], x[..., 1::2]; c, s = cos[None, :, None, :], sin[None, :, None, :]
        return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1).flatten(-2)


class SwiGLUMLP(nn.Module):
    def __init__(self, d, h, down_std=0.02):
        super().__init__(); self.g = nn.Linear(d, h, bias=False); self.u = nn.Linear(d, h, bias=False); self.down = nn.Linear(h, d, bias=False)
        for m in (self.g, self.u): nn.init.normal_(m.weight, std=0.02)
        nn.init.normal_(self.down.weight, std=down_std)

    def forward(self, x): return self.down(F.silu(self.g(x)) * self.u(x))


def use_sdpa(x): return USE_SDPA[0]


def install():
    for name, attrs in {"v5.model.block": {"SwiGLUMLP": SwiGLUMLP}, "v5.model.rope": {"RotaryEmbedding": RotaryEmbedding}, "v5.model.gsa": {"use_sdpa": use_sdpa}}.items():
        try:
            if importlib.util.find_spec(name) is not None: continue
        except ModuleNotFoundError: pass
        m = types.ModuleType(name); m.__dict__.update(attrs); sys.modules[name] = m
