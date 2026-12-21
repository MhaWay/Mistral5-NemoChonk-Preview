"""Run from the installed hybrid environment on GB10. No checkpoint needed."""
import torch as t
import vllm._C_stable_libtorch  # CUDA extension, requires GPU runtime
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_fp8_cache import write_fp8_rows, FP8_ROW_BYTES
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_triton import triton_sparse_mqa_fp8_gather_bf16 as gather, triton_sparse_mqa_fp8_fwd as attention

assert FP8_ROW_BYTES == 288 and t.cuda.is_available()
t.manual_seed(2026)
x = t.randn(128,512,device='cuda',dtype=t.bfloat16)
x[0].zero_()
x[1] = t.tensor([0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6],device='cuda').repeat(32)
cache = t.zeros(2,64,288,dtype=t.uint8,device='cuda')
slots = t.arange(128,device='cuda').flip(0)
slots[-1] = -1
write_fp8_rows(x[:,:256],x[:,256:],cache,slots)
flat = cache.view(128,1,288)
rows = slots.int()
y = gather(flat,rows)[:,0]
assert not flat[0].any()
a = x.float().reshape(128,32,16)
sc = (a.abs().amax(-1,True)/6).clamp(2**-9,448).to(t.float8_e4m3fn).float()
z = a.abs()/sc
m = sum((z > b if i%2==0 else z >= b).int() for i,b in enumerate([.25,.75,1.25,1.75,2.5,3.5,5]))
levels = t.tensor([0,.5,1,1.5,2,3,4,6],device='cuda')
expected = (levels[m.long()]*a.sign()*sc).reshape(128,512).bfloat16()
expected[-1].zero_()
if not t.equal(y,expected):
    for i,j in (y!=expected).nonzero()[:5].tolist():
        print("KV mismatch",i,j,"input",x[i,j].item(),"scale ref",sc[i,j//16,0].item(),
              "scale stored",flat[slots[i],0,256+j//16].view(t.float8_e4m3fn).item(),
              "actual",y[i,j].item(),"expected",expected[i,j].item())
t.testing.assert_close(y,expected,rtol=0,atol=0)
q = t.randn(2,16,256,device='cuda',dtype=t.bfloat16)
idx = rows.view(1,1,128).repeat(2,1,1)
logits = q.float() @ expected[:-1,:256].float().T / 16
ref = logits.softmax(-1) @ expected[:-1,256:].float()
for splits in (1,2):
    out = attention(q,flat,idx,1/16,num_splits=splits)[0]
    t.testing.assert_close(out.float(),ref,rtol=.04,atol=.008)
print('GPU writer, gather, attention OK')
