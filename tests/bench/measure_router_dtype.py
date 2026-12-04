# Router dtype audit: how many tokens change their top-k set when the router / bias is cast to bf16/fp16, dropped, or drifted. Run: PYTHONPATH=. python tests/bench/measure_router_dtype.py (synthetic data)
import torch
torch.manual_seed(0)
E,K,d,N=96,8,512,20000
W=torch.randn(E,d)*0.05/d**0.5; x=torch.randn(N,d)
raw=x@W.t(); s=torch.sigmoid(raw)
def sel(score,bias): return torch.topk(score+bias,K,-1).indices.sort(-1).values
def flips(a,b): return float((a!=b).any(-1).float().mean()), float((a!=b).float().mean())
for name,off in [("zero-mean bias std .05",0.0),("drifted mean 0.34",0.34),("drifted mean 3",3.0),("tiered-drift mean 37",37.0)]:
    b=torch.randn(E)*0.05+off
    ref=sel(s,b)
    print(name)
    print("  drop bias        sets differ %.3f  slots %.3f"%flips(ref,sel(s,0.)))
    for dt in (torch.bfloat16,torch.float16):
        print("  bias->%s     sets differ %.3f  slots %.3f"%((str(dt)[6:],)+flips(ref,sel(s,b.to(dt).float()))))
    bc=b-b.mean()
    print("  centered->bf16   sets differ %.3f  slots %.3f"%flips(ref,sel(s,bc.to(torch.bfloat16).float())))
b=torch.randn(E)*0.05
ref=sel(s,b)
print("router fully in bf16 (x,W,bias,scores bf16): sets differ %.3f slots %.3f"%flips(ref,sel(torch.sigmoid((x.bfloat16()@W.bfloat16().t())),b.bfloat16()).float() if False else torch.topk((torch.sigmoid(x.bfloat16()@W.bfloat16().t())+b.bfloat16()),K,-1).indices.sort(-1).values))
print("bf16 matmul only, fp32 sigmoid/bias: %.3f %.3f"%flips(ref,sel(torch.sigmoid((x.bfloat16()@W.bfloat16().t()).float()),b)))
# TF32
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32=True
    r=(x.cuda()@W.cuda().t()).cpu(); 
    print("tf32 matmul: %.3f %.3f"%flips(ref,sel(torch.sigmoid(r),b)))
