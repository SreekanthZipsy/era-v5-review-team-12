# Prototype: torch flex_attention (block-sparse sliding window + doc + padding mask) vs SDPA with a dense bool mask, T=8192, 32q/8kv heads, hd 128 (needs CUDA, torch>=2.5).
import torch, time, math
import torch.nn.functional as F
from torch.nn.attention.flex_attention import flex_attention, create_block_mask
torch.manual_seed(0)
B,T,H,Hk,hd,W=1,8192,32,8,128,4096
q=torch.randn(B,H,T,hd,device="cuda",dtype=torch.bfloat16,requires_grad=True)
k=torch.randn(B,Hk,T,hd,device="cuda",dtype=torch.bfloat16,requires_grad=True); v=torch.randn_like(k).requires_grad_(True)
doc=torch.zeros(B,T,dtype=torch.long,device="cuda"); doc[:,T//2:]=1; keep=torch.ones(B,T,dtype=torch.bool,device="cuda")
def mask_mod(b,h,qi,ki): return (qi>=ki)&(qi-ki<W)&(doc[b,qi]==doc[b,ki])&keep[b,ki]
bm=create_block_mask(mask_mod,B,None,T,T,device="cuda")
print("block sparsity", bm.sparsity(), "%")
fl=torch.compile(flex_attention)
def f_flex(): return fl(q,k,v,block_mask=bm,enable_gqa=True)
pos=torch.arange(T,device="cuda"); dd=pos[:,None]-pos[None,:]
al=((dd>=0)&(dd<W))[None]&(doc[:,:,None]==doc[:,None,:])&keep[:,None,:]
def f_sdpa(): return F.scaled_dot_product_attention(q,k,v,attn_mask=al[:,None],enable_gqa=True)
def bench(f,n=5):
    g=torch.randn(B,H,T,hd,device="cuda",dtype=torch.bfloat16)
    def fb(): f().backward(g)
    for _ in range(2): fb()
    torch.cuda.synchronize(); t=time.time()
    for _ in range(n): fb()
    torch.cuda.synchronize(); a=(time.time()-t)/n*1e3
    torch.cuda.synchronize(); t=time.time()
    for _ in range(n): f()
    torch.cuda.synchronize(); return (time.time()-t)/n*1e3, a
a=f_flex(); b=f_sdpa(); print("max diff flex vs sdpa", float((a.float()-b.float()).abs().max()))
print("full-mask sdpa (T x T mask) fwd, fwd+bwd ms", bench(f_sdpa)); print("flex fwd, fwd+bwd ms", bench(f_flex))
