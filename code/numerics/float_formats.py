"""CPU format inspection and executable worked examples for Chapter 40."""
import argparse
import struct
import torch


def fields(value, dtype):
    x = torch.tensor(value, dtype=dtype)  # scalar
    if dtype == torch.float32:
        bits = struct.unpack('>I', struct.pack('>f', x.item()))[0]
        raw = f'{bits:032b}'
        return raw[0], raw[1:9], raw[9:]
    bits = int(x.view(torch.int16).item()) & 0xffff
    raw = f'{bits:016b}'
    return raw[0], raw[1:9], raw[9:]


def nvfp4_example():
    """Illustrative nearest-level decoder; not a production NVFP4 packer."""
    levels = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])  # (8,)
    x = torch.tensor([0., .25, .5, .75, 1., 1.5, 2., 3.] * 2)  # (16,)
    tensor_scale, block_scale = 2., .25
    normalized = x / (tensor_scale * block_scale)  # (16,)
    indices = (normalized[:, None] - levels[None, :]).abs().argmin(1)  # (16,)
    q = levels[indices]  # (16,)
    restored = q * block_scale * tensor_scale  # (16,)
    return x, q, restored


def formats():
    print('format bits eps tiny(normal) max')
    for name, dtype in [('fp32', torch.float32), ('bf16', torch.bfloat16),
                        ('fp16', torch.float16), ('fp8_e4m3fn', torch.float8_e4m3fn),
                        ('fp8_e5m2', torch.float8_e5m2)]:
        f = torch.finfo(dtype)
        print(f'{name} {f.bits} {f.eps:.9g} {f.tiny:.9g} {f.max:.9g}')
    print('tf32: no torch dtype/finfo; fp32 storage; documented arithmetic eps =', 2.**-10)
    dtype = getattr(torch, 'float4_e2m1fn_x2', None)
    print('fp4 dtype:', dtype)
    try:
        info = torch.finfo(dtype)
        print('fp4 finfo:', info)
    except (TypeError, RuntimeError) as exc:
        print('fp4 finfo unavailable:', type(exc).__name__, str(exc))
    print('fp4 e2m1 simulated levels:', [0., .5, 1., 1.5, 2., 3., 4., 6.])
    for dtype in [torch.float32, torch.bfloat16]:
        print(str(dtype), '6.5 fields:', ' '.join(fields(6.5, dtype)))
        print('decode =', (1 + .5 + .125) * 2**2)
    for dtype in [torch.float32, torch.bfloat16, torch.float16]:
        one = torch.tensor(1., dtype=dtype)  # scalar
        print(str(dtype), 'nextafter(1)=', torch.nextafter(one, torch.tensor(2., dtype=dtype)).item(),
              'smallest_subnormal=', torch.nextafter(torch.tensor(0., dtype=dtype), one).item())
    print('bf16 number line:', torch.tensor([.9921875, .99609375, 1., 1.0078125, 1.015625]).tolist())
    print('worked rounding 1.003 -> bf16:', torch.tensor(1.003).bfloat16().float().item())
    print('worked abs/relative:', abs(1.-1.003), abs(1.-1.003)/1.003)
    print('layout s/e/f:', [(1,8,23),(1,8,10),(1,8,7),(1,5,10),(1,4,3),(1,5,2),(1,2,1)])
    print('normal example s/E/bias/f:', 0, 129, 127, .625)
    print('bf16 rounding unit:', 2.**-8, 'fp32 rounding unit:', 2.**-24)


def fp4():
    x, q, restored = nvfp4_example()
    print('tensor_scale=2 block_scale=.25 product=.5 block_values=16')
    print('original:', x.tolist())
    print('e2m1:', q.tolist())
    print('decoded:', restored.tolist())
    print('max_abs_error:', (restored-x).abs().max().item())
    print('illustrative 0.6 normalized/rounded/restored/error:', .6/.5, 1., 1.*.5, abs(.6-.5))
    print('scale .25 E4M3 round trip:', torch.tensor(.25).to(torch.float8_e4m3fn).float().item())
    print('bytes per block payload/scales:', 16*4/8, 8/8, 'bits/value:', (16*4+8)/16)
    print('fp16 ratio excluding tensor scale:', 16/4.5)
    print('PFLOP decimal operations/sec:', 10**15)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--fp4', action='store_true')
    args = parser.parse_args()
    fp4() if args.fp4 else formats()
