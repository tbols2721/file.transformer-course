"""Weighted random windows over read-only memmaps; no windows cross a shard."""
import argparse, bisect, json, time
from pathlib import Path
import numpy as np
import torch

class ShardLoader:
    def __init__(self,index,block=128,batch=16,seed=0):
        self.index=Path(index); self.manifest=json.loads(self.index.read_text())
        if self.manifest['dtype']!='<u2': raise ValueError('unsupported dtype')
        self.block,self.batch=block,batch; self.rng=np.random.default_rng(seed)
        if block<1 or batch<1: raise ValueError('positive block and batch required')
        self.maps=[]; counts=[]
        for f in self.manifest['files']:
            path=self.index.parent/f['name']
            if path.stat().st_size!=f['bytes'] or f['bytes']%2: raise ValueError('invalid shard length')
            m=np.memmap(path,dtype='<u2',mode='r')
            self.maps.append(m); counts.append(max(0,len(m)-block))
        self.cumulative=np.cumsum(counts)
        if not len(self.cumulative) or self.cumulative[-1]==0: raise ValueError('no legal windows')
    def batch_numpy(self):
        starts=self.rng.integers(0,self.cumulative[-1],self.batch)
        windows=[]
        for start in starts:
            shard=bisect.bisect_right(self.cumulative,int(start))
            offset=int(start)-(int(self.cumulative[shard-1]) if shard else 0)
            windows.append(self.maps[shard][offset:offset+self.block+1])
        packed=np.stack(windows).astype(np.int64)  # (B,T+1), deliberate allocation and dtype widening
        return packed[:,:-1],packed[:,1:]  # (B,T), shifted targets
    def batch_torch(self,device='cpu',pin=False):
        x,y=self.batch_numpy()
        x,y=torch.from_numpy(x),torch.from_numpy(y)  # (B,T), share the int64 host arrays
        if pin: x,y=x.pin_memory(),y.pin_memory()  # (B,T), allocates page-locked storage
        return x.to(device,non_blocking=pin),y.to(device,non_blocking=pin)  # (B,T)
    def sequential(self):
        for m in self.maps:
            for start in range(0,len(m)-self.block,self.block):
                yield m[start:start+self.block],m[start+1:start+self.block+1]

def main():
    p=argparse.ArgumentParser(); p.add_argument('--iterations',type=int,default=300); a=p.parse_args()
    loader=ShardLoader('work/chapters/ch39/shards/train.index.json')
    m=loader.maps[0]; view=m[10:20]
    print('memmap dtype',m.dtype,'view shares memory',np.shares_memory(m,view),'writable',view.flags.writeable)
    x,y=loader.batch_numpy(); t=torch.from_numpy(x)
    print('shape',x.shape,'dtype',x.dtype,'shift correct',bool(np.array_equal(x[:,1:],y[:,:-1])))
    print('torch shares int64 buffer',t.data_ptr()==x.ctypes.data)
    loader.batch_numpy(); start=time.perf_counter()
    for _ in range(a.iterations): loader.batch_torch()
    seconds=time.perf_counter()-start
    print('warm CPU loader batches',a.iterations,'tokens',a.iterations*loader.block*loader.batch,'seconds',round(seconds,6),'tokens/s',round(a.iterations*loader.block*loader.batch/seconds))
if __name__=='__main__': main()
