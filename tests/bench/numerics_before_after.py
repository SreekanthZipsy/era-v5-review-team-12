"""Before/after table for the PR 2 numerics changes, on NORMAL input (randn activations, softmax routing weights, gains ~U[0.5, 1.5]).

"before" = the original code (reproduced inline below, identical to main), "after" = the current v5.model code.
Errors are measured against a float64 reference. Timings and memory need CUDA (skipped on CPU-only machines).

Run from the repo root:  PYTHONPATH=. python tests/bench/numerics_before_after.py
"""
import time

import torch

import v5.model.moe as M
from v5.model.norms import RMSNorm

torch.manual_seed(0)


# ---------- the original (before) implementations, copied from main ----------
def old_combine(ye, order, N, K):
    inv = torch.empty_like(order); inv[order] = torch.arange(order.numel(), device=order.device)
    return ye.float()[inv].view(N, K, ye.shape[-1]).sum(1)


def old_rmsnorm(norm, x):
    xf = x.float()
    y = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + norm.eps)).to(x.dtype)
    return norm.weight.to(x.dtype) * y


def rel(a, ref):
    return float((a.double() - ref).norm() / ref.norm())


def bench(fn, n=20):
    for _ in range(3):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t = time.time()
    for _ in range(n):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.time() - t) / n * 1e3


rows = []

# ---------- 1. routed output: bf16 expert outputs x routing weights (N=4096, K=8, d=1024) ----------
N, K, d = 4096, 8, 1024
order = torch.randint(0, 32, (N * K,)).argsort(stable=True)
ye = torch.randn(N * K, d).bfloat16()                      # normal expert outputs, bf16
w = torch.softmax(torch.randn(N, K), -1)                   # normal routing weights, fp32
inv = torch.empty_like(order); inv[order] = torch.arange(N * K)
ref = (ye.double()[inv].view(N, K, d) * w.double()[..., None]).sum(1)     # float64 reference
before_c = old_combine(ye * w.reshape(-1)[order].reshape(-1, 1).bfloat16(), order, N, K)   # before (as in the layer): rows in sorted order, weight rounded to bf16 first
after_c = M.combine_rows(ye, order, N, K, w)                              # after: weight multiplied in fp32 inside combine
rows.append(("routed output, combine (fp32), rel. error vs fp64", f"{rel(before_c, ref):.2e}", f"{rel(after_c, ref):.2e}"))
rows.append(("routed output after final bf16 cast, rel. error", f"{rel(before_c.bfloat16(), ref):.2e}", f"{rel(after_c.bfloat16(), ref):.2e}"))

# ---------- 2. RMSNorm, bf16 input [2048, 4096], gain U[0.5, 1.5] ----------
norm = RMSNorm(4096)
norm.weight.data.uniform_(0.5, 1.5)
x = torch.randn(2048, 4096).bfloat16()
xd = x.double()
ref_n = xd * torch.rsqrt(xd.pow(2).mean(-1, keepdim=True) + norm.eps) * norm.weight.double()
b_n, a_n = old_rmsnorm(norm, x).double(), norm(x).double()
rows.append(("RMSNorm bf16 mean abs error vs fp64", f"{float((b_n - ref_n).abs().mean()):.5f}", f"{float((a_n - ref_n).abs().mean()):.5f}"))
rows.append(("RMSNorm bf16 max abs error vs fp64", f"{float((b_n - ref_n).abs().max()):.4f}", f"{float((a_n - ref_n).abs().max()):.4f}"))

# ---------- 3. RMSNorm, fp64 input [7, 64] ----------
n64 = RMSNorm(64).double(); n64.weight.data.uniform_(0.5, 1.5)
x64 = torch.randn(7, 64, dtype=torch.float64)
ref64 = x64 * torch.rsqrt(x64.pow(2).mean(-1, keepdim=True) + n64.eps) * n64.weight
rows.append(("RMSNorm fp64 input, max abs error", f"{float((old_rmsnorm(n64, x64) - ref64).abs().max()):.1e}", f"{float((n64(x64) - ref64).abs().max()):.1e}"))

# ---------- 4. fp32 input is bit-identical ----------
x32 = torch.randn(2048, 4096)
rows.append(("RMSNorm fp32 input, bit-identical output", "-", str(bool(torch.equal(old_rmsnorm(norm, x32), norm(x32))))))

# ---------- 5. timing and memory (CUDA only) ----------
if torch.cuda.is_available():
    dev = "cuda"
    normc = RMSNorm(4096).to(dev); normc.weight.data.uniform_(0.5, 1.5)
    xc = torch.randn(16384, 4096, device=dev, dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn_like(xc)

    def fb(f):
        def r():
            xc.grad = None; f().backward(g)
        return r

    def retained(f):
        torch.cuda.synchronize(); base = torch.cuda.memory_allocated(); y = f(); torch.cuda.synchronize()
        mb = (torch.cuda.memory_allocated() - base) / 2**20; del y; return mb

    rows.append(("RMSNorm bf16 [16384,4096] fwd+bwd ms", f"{bench(fb(lambda: old_rmsnorm(normc, xc)), 10):.1f}", f"{bench(fb(lambda: normc(xc)), 10):.1f}"))
    rows.append(("RMSNorm bf16 [16384,4096] retained for backward MB", f"{retained(lambda: old_rmsnorm(normc, xc)):.0f}", f"{retained(lambda: normc(xc)):.0f}"))

    # layer-path combine: N=16384, K=8, d=1024, bf16 (before = ye*w in bf16, then old combine)
    Nc, Kc, dc = 16384, 8, 1024
    orderc = torch.randint(0, 32, (Nc * Kc,), device=dev).argsort(stable=True)
    yec = torch.randn(Nc * Kc, dc, device=dev, dtype=torch.bfloat16, requires_grad=True)
    wc = torch.softmax(torch.randn(Nc, Kc, device=dev), -1).requires_grad_(True)

    def before_layer():
        return old_combine(yec * wc.reshape(-1)[orderc].reshape(-1, 1).to(torch.bfloat16), orderc, Nc, Kc)

    def after_layer():
        return M.combine_rows(yec, orderc, Nc, Kc, wc)

    rows.append(("routing combine (layer path) fwd ms", f"{bench(before_layer):.2f}", f"{bench(after_layer):.2f}"))
    rows.append(("routing combine (layer path) fwd+bwd ms", f"{bench(lambda: before_layer().sum().backward()):.2f}",
                 f"{bench(lambda: after_layer().sum().backward()):.2f}"))
else:
    rows.append(("timing and memory", "skipped (no CUDA)", "skipped (no CUDA)"))

print("| Quantity | Before (main) | After (PR 2) |")
print("|---|---|---|")
for name, b, a in rows:
    print(f"| {name} | {b} | {a} |")
