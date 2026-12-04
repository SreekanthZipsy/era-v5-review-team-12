# Micro-benchmark old vs new combine_rows (needs CUDA). Run from the repo root: PYTHONPATH=. python tests/bench/bench_moe_combine.py
# NOTE: the "new" function here is the no-weight variant; the weighted variant is v5.model.moe.combine_rows(..., w).
import torch, time
import v5.model.moe as M
def old_combine(ye, order, N, K):   # the pre-review implementation, kept here for the comparison
    inv = torch.empty_like(order); inv[order] = torch.arange(order.numel(), device=order.device)
    return ye.float()[inv].view(N, K, ye.shape[-1]).sum(1)
torch.manual_seed(0)
def bench(f, n=50):
    for _ in range(5): f()
    torch.cuda.synchronize(); t=time.time()
    for _ in range(n): f()
    torch.cuda.synchronize(); return (time.time()-t)/n*1e3
def _unused(ye, order, N, K):
    inv = torch.empty_like(order); inv[order] = torch.arange(order.numel(), device=order.device)
    return ye[inv].view(N, K, ye.shape[-1]).sum(1, dtype=torch.float32)
for N,d,dt in [(16384,1024,torch.bfloat16),(16384,1024,torch.float32),(4096,2048,torch.bfloat16)]:
    K=8; order = torch.randint(0,32,(N*K,),device="cuda").argsort(stable=True)
    ye = torch.randn(N*K,d,device="cuda",dtype=dt).requires_grad_(True)
    a=old_combine(ye,order,N,K); b=M.combine_rows(ye,order,N,K)
    print(N,d,dt,"bitwise fwd equal",torch.equal(a,b), "maxdiff", float((a-b).abs().max()))
    g=torch.randn_like(a); ga,=torch.autograd.grad(a,ye,g); gb,=torch.autograd.grad(b,ye,g); print("   bwd equal",torch.equal(ga,gb))
    print("   fwd ms cur %.3f new %.3f"%(bench(lambda:old_combine(ye,order,N,K)),bench(lambda:M.combine_rows(ye,order,N,K))))
    def fb(f):
        def r(): f(ye,order,N,K).backward(g)
        return r
    print("   fwd+bwd ms cur %.3f new %.3f"%(bench(fb(old_combine),20),bench(fb(M.combine_rows),20)))
    torch.cuda.reset_peak_memory_stats(); base=torch.cuda.memory_allocated(); old_combine(ye.detach(),order,N,K); p1=torch.cuda.max_memory_allocated()-base
    torch.cuda.reset_peak_memory_stats(); M.combine_rows(ye.detach(),order,N,K); p2=torch.cuda.max_memory_allocated()-base
    print("   peak extra MB cur %.0f new %.0f"%(p1/2**20,p2/2**20))
# determinism under deterministic algorithms
torch.use_deterministic_algorithms(True)
N,d=2048,256;K=8;order=torch.randint(0,32,(N*K,),device="cuda").argsort(stable=True)
ye=torch.randn(N*K,d,device="cuda",dtype=torch.bfloat16,requires_grad=True)
r=[]
for _ in range(3):
    o=M.combine_rows(ye,order,N,K); g,=torch.autograd.grad(o,ye,torch.ones_like(o)); r.append((o.clone(),g.clone()))
print("deterministic new:", all(torch.equal(r[0][0],x[0]) and torch.equal(r[0][1],x[1]) for x in r))
# routing weights bf16 vs fp32 error
w=torch.softmax(torch.randn(100000,8),-1); y=torch.randn(100000,8,1024,device="cuda").bfloat16(); 
w=w.cuda(); ex=(y.double()*w.double()[...,None]).sum(1)
cur=(y*w.bfloat16()[...,None]).float().sum(1).double(); fp=(y.float()*w[...,None]).sum(1).double()
print("w in bf16 rel err %.3e ; w in fp32 rel err %.3e"%(float((cur-ex).norm()/ex.norm()), float((fp-ex).norm()/ex.norm())))
