"""CPU arithmetic: ideal weight-only traffic; not a serving benchmark."""
for name,total,active in [('3B',3,3),('8B',8,8),('30B-A3B',30,3),('70B',70,70)]:
    for dtype,b in [('bf16',2),('fp8',1),('int4',.5)]:
        gb=total*b
        print(f'{name:8} {dtype:4} weights={gb:5.1f} GB ({gb*1e9/2**30:5.1f} GiB) ideal={262/(active*b):6.2f} tok/s')
for layers,heads,d in [(32,8,128),(16,4,256)]:
    for b in [2,1]:
        per=2*layers*heads*d*b
        print(f'KV L={layers} Hkv={heads} d={d} bytes={b}: {per} B/token, 32K={per*32768/2**30:.2f} GiB, 256K={per*262144/2**30:.2f} GiB')
print(f'Qwen ideal pure int4 27B: {262/(27*.5):.2f} tok/s')
print(f'Qwen file-traffic proxy 23.4 GB: {262/23.4:.2f} tok/s')
print(f'Example energy 60 W for 8 h: {60*8/1000:.3f} kWh')
