"""CPU failure reproductions; GPU matmul/AMP probes are opt-in."""
import argparse
import math
import time
import numpy as np
import torch


def kahan(values):
    total, compensation = np.float32(0), np.float32(0)
    for value in values:
        adjusted = np.float32(value - compensation)
        updated = np.float32(total + adjusted)
        compensation = np.float32((updated-total)-adjusted)
        total = updated
    return float(total)


def serial_dot(a, b, dtype):
    total = torch.tensor(0., dtype=dtype)  # scalar
    for x, y in zip(a, b):
        product = (x.to(dtype) * y.to(dtype)).to(dtype)  # scalar
        total = (total + product).to(dtype)  # scalar; explicitly rounded each addition
    return total.item()


def gamma(n, unit):
    if n*unit >= 1:
        return math.inf
    return n*unit/(1-n*unit)


def errors():
    torch.manual_seed(0)
    print('dot: n bf16_abs fp32_abs fp32_gamma_n_times_sumabs')
    for n in [16, 64, 256, 1024]:
        a = torch.randn(n)  # (n,)
        b = torch.randn(n)  # (n,)
        ref = (a.double()*b.double()).sum().item()
        print(n, f'{abs(serial_dot(a,b,torch.bfloat16)-ref):.8g}',
              f'{abs(serial_dot(a,b,torch.float32)-ref):.8g}',
              f'{gamma(n,2**-24)*(a.double()*b.double()).abs().sum().item():.8g}')
    print('bound worked n/u/sumabs/gamma/bound:', 16, 2**-24, 16., gamma(16,2**-24), gamma(16,2**-24)*16)
    x = torch.full((1_000_000,), .001, dtype=torch.bfloat16)  # (1000000,)
    ref = x.double().sum().item()
    print('sum million bf16-stored .001: represented reference=', ref)
    print('bf16 output=', x.sum().item(), 'fp32 output=', x.sum(dtype=torch.float32).item(),
          'Kahan fp32=', kahan(x.float().numpy()))
    native = torch.full((1_000_000,), .001)  # (1000000,)
    print('fp32-stored .001: ref=', native.double().sum().item(), 'sum=', native.sum().item(),
          'Kahan=', kahan(native.numpy()))
    total = torch.tensor(0., dtype=torch.bfloat16)  # scalar
    for _ in range(4096):
        total += torch.tensor(.001, dtype=torch.bfloat16)  # scalar
    print('explicit serial bf16 first 4096 additions=', total.item())
    logits = torch.tensor([100., 101.])  # (2,)
    naive = logits.exp()/logits.exp().sum()  # (2,)
    safe = torch.softmax(logits, dim=0)  # (2,)
    print('softmax logits=', logits.tolist(), 'naive=', naive.tolist(), 'stable=', safe.tolist())
    x = torch.tensor([10000.,10001.,10002.])  # (3,)
    raw = x.square().mean()-x.mean().square()  # scalar
    centered = ((x-x.mean())**2).mean()  # scalar
    print('variance E[x2]-E[x]2=', raw.item(), 'centered=', centered.item(),
          'fp64=', x.double().var(correction=0).item())
    print('variance components:', x.square().mean().item(), x.mean().square().item())
    for dtype in [torch.float32,torch.bfloat16,torch.float16]:
        print('range/rounding', str(dtype), torch.tensor([70000.,1e-8,1.001],dtype=dtype).float().tolist())
    for dtype in [torch.float32,torch.bfloat16]:
        w = torch.tensor(1.,dtype=dtype)  # scalar
        for _ in range(100):
            w -= .001
        print('100 weight updates', str(dtype), w.item())
    g, scale = 1e-8, 65536.
    scaled = torch.tensor(g*scale,dtype=torch.float16).float().item()/scale
    print('scale worked g/S/Sg/unscaled:', g,scale,g*scale,scaled)
    print('clip worked g/norm/max/coefficient/result:', [3,4],5,1,1/5,[.6,.8])
    print('nonassociative:', (np.float32(1e8)+np.float32(-1e8))+np.float32(1),
          np.float32(1e8)+(np.float32(-1e8)+np.float32(1)))


def overflow(device):
    for dtype in [torch.float32,torch.float16,torch.bfloat16]:
        a = torch.full((2,2),200.,dtype=dtype,device=device)  # (2,2)
        y = a @ a  # (2,2)
        print('200*200+200*200',str(dtype),y.float().cpu().tolist())
    a = torch.randn(256,256,device=device)  # (256,256)
    b = torch.randn(256,256,device=device)  # (256,256)
    ref = a.double() @ b.double()  # (256,256)
    for dtype in [torch.float32,torch.float16,torch.bfloat16]:
        c = a.to(dtype) @ b.to(dtype)  # (256,256)
        print('256 matmul L2_relative',str(dtype), ((c.double()-ref).norm()/ref.norm()).item())


def autocast_probe(device):
    for dtype in [torch.bfloat16,torch.float16]:
        layer = torch.nn.Linear(16,16,device=device)  # weights (16,16)
        x = torch.randn(8,16,device=device)  # (8,16)
        with torch.autocast(device,dtype=dtype):
            y = layer(x)  # (8,16)
            p = y.softmax(-1)  # (8,16)
            loss = torch.nn.functional.cross_entropy(y,torch.zeros(8,dtype=torch.long,device=device))  # scalar
            print('autocast',str(dtype),'linear',y.dtype,'softmax',p.dtype,'sum',y.sum().dtype,'loss',loss.dtype)
        loss.backward()
        opt = torch.optim.AdamW(layer.parameters())
        opt.step()
        state = opt.state[layer.weight]
        print('weight/grad/exp_avg/exp_avg_sq:',layer.weight.dtype,layer.weight.grad.dtype,
              state['exp_avg'].dtype,state['exp_avg_sq'].dtype)


def timed(fn, reps=5):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(reps):
        fn()
    end.record(); end.synchronize()
    return start.elapsed_time(end)/reps


def matmuls(n):
    torch.manual_seed(0)
    print('matmul n=',n,'FLOPs=',2*n**3)
    print('entry allow_tf32 matmul/cudnn:',torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32)
    a = torch.randn(n,n,device='cuda')  # (n,n)
    b = torch.randn(n,n,device='cuda')  # (n,n)
    torch.set_float32_matmul_precision('highest')
    t = time.perf_counter()
    ref = a.double() @ b.double()  # (n,n); exact same fp32 input values
    torch.cuda.synchronize()
    print('fp64 reference seconds:',round(time.perf_counter()-t,3))
    for precision in ['highest','high']:
        torch.set_float32_matmul_precision(precision)
        c = a @ b  # (n,n)
        ms = timed(lambda:a@b)
        diff = c.double()-ref  # (n,n)
        print(precision,'allow_tf32=',torch.backends.cuda.matmul.allow_tf32,'ms=',round(ms,4),
              'TFLOPS=',round(2*n**3/(ms/1000)/1e12,3),
              'L2_rel=',f'{(diff.norm()/ref.norm()).item():.8g}',
              'maxabs/refmax=',f'{(diff.abs().max()/ref.abs().max()).item():.8g}')
    torch.set_float32_matmul_precision('highest')
    f8 = torch.float8_e4m3fn
    sa = a.abs().amax()/torch.finfo(f8).max  # scalar
    sb = b.abs().amax()/torch.finfo(f8).max  # scalar
    a8 = (a/sa).to(f8)  # (n,n), row-major
    b8 = (b/sb).to(f8).t().contiguous().t()  # (n,n), column-major view
    fn = lambda:torch._scaled_mm(a8,b8,scale_a=sa,scale_b=sb,out_dtype=torch.bfloat16)
    try:
        c = fn()  # (n,n)
        ms = timed(fn)
        print('fp8_e4m3 scaled_mm scales=',sa.item(),sb.item(),'ms=',round(ms,4),
              'TFLOPS=',round(2*n**3/(ms/1000)/1e12,3),'L2_rel=',f'{((c.double()-ref).norm()/ref.norm()).item():.8g}',
              'maxabs/refmax=',f'{((c.double()-ref).abs().max()/ref.abs().max()).item():.8g}')
    except (RuntimeError,TypeError) as exc:
        print('fp8 unverified:',type(exc).__name__,str(exc).splitlines()[0])
    try:
        import transformer_engine.pytorch as te
        from transformer_engine.common.recipe import DelayedScaling, Format
        lin = te.Linear(256,256,bias=False,params_dtype=torch.bfloat16).cuda()  # (256,256)
        x = torch.randn(256,256,device='cuda',dtype=torch.bfloat16)  # (256,256)
        recipe = DelayedScaling(fp8_format=Format.HYBRID)
        def te_forward():
            ctx = te.autocast(enabled=True,recipe=recipe) if hasattr(te,'autocast') else te.fp8_autocast(enabled=True,fp8_recipe=recipe)
            with ctx:
                return lin(x)  # (256,256)
        y = te_forward()  # (256,256)
        base = x.float() @ lin.weight.float().t()  # (256,256)
        print('TE Linear ms=',timed(te_forward),'L2_rel=',((y.float()-base).norm()/base.norm()).item())
    except (ImportError,RuntimeError,TypeError,OSError) as exc:
        print('TE unverified:',type(exc).__name__,str(exc).splitlines()[0])


def determinism(device="cpu"):
    torch.use_deterministic_algorithms(True)
    print('deterministic enabled:',torch.are_deterministic_algorithms_enabled())
    torch.manual_seed(0)
    x = torch.randn(1024)  # (1024,)
    print('CPU repeat sum equal:',torch.equal(x.sum(),x.sum()))
    torch.use_deterministic_algorithms(False)
    print('deterministic restored:',torch.are_deterministic_algorithms_enabled())
    if device == 'cuda':
        values = torch.randn(2_000_000,device=device)  # (2000000,)
        bins = torch.randint(64,(2_000_000,),device=device)  # (2000000,)
        for strict in [False,True]:
            torch.use_deterministic_algorithms(strict)
            a = torch.zeros(64,device=device).scatter_add_(0,bins,values)  # (64,)
            b = torch.zeros(64,device=device).scatter_add_(0,bins,values)  # (64,)
            print('scatter strict=',strict,'bitwise_equal=',torch.equal(a,b),'max_abs_diff=',(a-b).abs().max().item())
        torch.use_deterministic_algorithms(False)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode',choices=['errors','overflow','autocast','matmuls','determinism'])
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--n',type=int,default=4096)
    args = p.parse_args()
    torch.manual_seed(0)
    if args.mode == 'matmuls':
        if args.device != 'cuda':
            p.error('matmuls requires --device cuda; CPU demonstrations use overflow')
        matmuls(args.n)
    else:
        {'errors':errors,'overflow':lambda:overflow(args.device),
         'autocast':lambda:autocast_probe(args.device),'determinism':lambda:determinism(args.device)}[args.mode]()
