# MTP attention profile (needs CUDA). v5.model.block/rope/gsa are STAND-INS (tests/gates/_stubs.py). Run: PYTHONPATH=. python tests/bench/profile_mtp.py
import sys; sys.path.insert(0, "tests/gates")
import _stubs; _stubs.install()
import torch, time
from v5.model.mtp import *
from torch.profiler import profile, ProfilerActivity
torch.manual_seed(0)
d,T,B=2048,8192,1
m=MTP(d,3,d_ffn=2048,n_heads=32,n_kv_heads=8,head_dim=128,window=4096).cuda().train()
h=torch.randn(B,T,d,device="cuda",requires_grad=True); e=torch.randn(B,T+3,d,device="cuda")
doc=torch.zeros(B,T,dtype=torch.long,device="cuda"); doc[:,T//2:]=1; am=torch.ones(B,T,dtype=torch.bool,device="cuda")
def step():
    with torch.autocast("cuda",dtype=torch.bfloat16): o=m(h,e,am,doc)
    sum(x.float().pow(2).mean() for x in o).backward()
for _ in range(2): step()
torch.cuda.synchronize(); t=time.time()
for _ in range(3): step()
torch.cuda.synchronize(); print("MTP fwd+bwd ms %.1f, peak GB %.2f"%((time.time()-t)/3*1e3, torch.cuda.max_memory_allocated()/2**30))
with profile(activities=[ProfilerActivity.CUDA,ProfilerActivity.CPU]) as p: step(); torch.cuda.synchronize()
print(p.key_averages().table(sort_by="cuda_time_total",row_limit=12,max_name_column_width=60,))
