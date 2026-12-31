"""Read little-endian GGUF v3 metadata/directory; fixture is not a llama.cpp model."""
import math
import struct
from pathlib import Path
import sys


METADATA_FORMATS = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}

def read_string(f, read, size):
    n = read('Q')
    if n > size-f.tell(): raise ValueError('Invalid string length')
    return f.read(n).decode('utf-8')

def read_gguf(path):
    with open(path, 'rb') as f:
        size = Path(path).stat().st_size; string = lambda: read_string(f, read, size)
        def read(fmt):
            n = struct.calcsize('<'+fmt); data = f.read(n)
            if len(data) != n: raise ValueError('Truncated GGUF')
            return struct.unpack('<'+fmt,data)[0]
        def value(kind):
            if kind == 8: return string()
            if kind == 9:
                subtype, count = read('I'), read('Q')
                if count > size: raise ValueError('Invalid array length')
                return [value(subtype) for _ in range(count)]
            if kind not in METADATA_FORMATS: raise ValueError('Unknown metadata type')
            return read(METADATA_FORMATS[kind])
        if f.read(4) != b'GGUF' or read('I') != 3: raise ValueError('Need little-endian GGUF v3')
        tensors, count = read('Q'), read('Q'); metadata, directory = {}, []
        if max(tensors,count)>size: raise ValueError('Invalid entry count')
        for _ in range(count): key = string(); metadata[key] = value(read('I'))
        for _ in range(tensors):
            name, ndim = string(), read('I')
            if not 1 <= ndim <= 4: raise ValueError('Invalid tensor rank')
            directory.append((name,tuple(read('Q') for _ in range(ndim)),read('I'),read('Q')))
        alignment = metadata.get('general.alignment',32)
        if not isinstance(alignment,int) or alignment<=0 or alignment & (alignment-1): raise ValueError('Invalid alignment')
        start = (f.tell()+alignment-1)//alignment*alignment
        for name,dims,kind,offset in directory:
            if offset % alignment or start+offset>size: raise ValueError('Invalid tensor offset')
            if kind==0 and start+offset+4*math.prod(dims)>size: raise ValueError('Truncated F32 tensor')
        return metadata,directory,start


def make_fixture(path):
    import torch
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from lab_gpt.my_gpt import GPT,GPTConfig
    torch.manual_seed(0)
    model = GPT(GPTConfig(32,16,2,4,2,32,8))
    # named_parameters removes the tied head alias: physical tensor stored once.
    tensors = [(name,p.detach().float().numpy()) for name,p in model.named_parameters()]
    def string(s):
        b=s.encode(); return struct.pack('<Q',len(b))+b
    metadata = [('general.name',8,'Chapter 19 tensor fixture'),('general.alignment',4,32)]
    header = b'GGUF'+struct.pack('<IQQ',3,len(tensors),len(metadata))
    for key,kind,val in metadata:
        header += string(key)+struct.pack('<I',kind)+(string(val) if kind==8 else struct.pack('<I',val))
    offset, payload = 0, b''
    for name,a in tensors:
        dims = tuple(reversed(a.shape))  # GGML dimension order: fastest-changing first.
        header += string(name)+struct.pack('<I',len(dims))+struct.pack('<'+'Q'*len(dims),*dims)+struct.pack('<IQ',0,offset)
        raw = a.tobytes(); payload += raw
        pad = (-len(raw))%32; payload += b'\0'*pad; offset += len(raw)+pad
    header += b'\0'*((-len(header))%32)
    Path(path).write_bytes(header+payload)
    return model


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("work/chapters/ch45"))
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    path = args.out / "lab-weights.gguf"
    make_fixture(path)
    meta, tensors, start = read_gguf(path)
    print('metadata',meta)
    print('tensors',len(tensors),'data start',start,'file bytes',path.stat().st_size)
    print('first tensor',tensors[0])
    with path.open('rb') as f:
        f.seek(start+tensors[0][3]); print('first F32',f'{struct.unpack("<f",f.read(4))[0]:.9f}')

if __name__=='__main__':
    main()
