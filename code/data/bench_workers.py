"""CPU DataLoader benchmark; each worker lazily opens read-only memmaps."""
import argparse,time
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader
from loader import ShardLoader

class Windows(Dataset):
    def __init__(self,index,block=128): self.index,self.block,self.loader=index,block,None
    def __len__(self): return 100000
    def __getitem__(self,i):
        if self.loader is None: self.loader=ShardLoader(self.index,self.block,1)
        self.loader.rng=np.random.default_rng(i)
        x,y=self.loader.batch_numpy()
        return torch.from_numpy(x[0]),torch.from_numpy(y[0])  # (T,), CPU arrays

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=0);a=p.parse_args()
    options=dict(batch_size=16,num_workers=a.workers,pin_memory=False)
    if a.workers: options.update(multiprocessing_context='spawn',persistent_workers=True)
    start=time.perf_counter();it=iter(DataLoader(Windows('work/chapters/ch39/shards/train.index.json'),**options))
    for _ in range(10): next(it)
    warmup=time.perf_counter()-start;start=time.perf_counter()
    for _ in range(100): next(it)
    elapsed=time.perf_counter()-start
    print('CPU DataLoader workers',a.workers,'pin',False,'warmup_seconds',round(warmup,4),'timed_batches',100,'seconds',round(elapsed,4),'tokens/s',round(100*16*128/elapsed))
if __name__=='__main__': main()
