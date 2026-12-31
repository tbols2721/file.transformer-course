"""Read safetensors headers, never load weights or initialize CUDA.

Runs on the Spark (needs the pinned weights under ~/data/models). Writes
work/chapters/ch57/checkpoint.json by default; the reference output is runs/57/checkpoint.json.
"""
import argparse,collections,json,math,struct
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
def inspect(path):
    c=json.loads((path/'config.json').read_text());quant=c.pop('quantization_config',{})
    tensors={};payload=0
    for shard in sorted(path.glob('*.safetensors')):
        with shard.open('rb') as f:
            n=struct.unpack('<Q',f.read(8))[0];h=json.loads(f.read(n))
        for name,entry in h.items():
            if name=='__metadata__':continue
            if name in tensors:raise ValueError('Duplicate tensor')
            tensors[name]=dict(entry,shard=shard.name)
            payload+=entry['data_offsets'][1]-entry['data_offsets'][0]
    ix=path/'model.safetensors.index.json'
    if ix.exists():
        index=json.loads(ix.read_text())
        assert set(index['weight_map'])==set(tensors)
        assert all(index['weight_map'][k]==v['shard'] for k,v in tensors.items())
    else:index={}
    groups=collections.Counter();params=collections.Counter()
    for name,t in tensors.items():
        group='mtp' if name.startswith('mtp') else 'other'
        if '.experts.' in name and group!='mtp':group='routed_experts'
        elif '.shared_experts.' in name and group!='mtp':group='shared_experts'
        elif '.layers.' in name and group!='mtp':
            i=int(name.split('.layers.')[1].split('.')[0]);group=c.get('layers_block_type',[])[i]
        elif 'embedding' in name or 'embed_tokens' in name:group='embedding'
        elif name=='lm_head.weight':group='head'
        groups[group]+=t['data_offsets'][1]-t['data_offsets'][0]
        if name.endswith('.weight') or name.endswith('.bias') or name.endswith('.A_log') or name.endswith('.D') or name.endswith('.dt_bias'):
            # A U8 .weight holds two packed 4-bit values per byte (NVFP4); count logical values.
            packed=t['dtype']=='U8' and name.endswith('.weight')
            params[group]+=math.prod(t['shape'])*(2 if packed else 1)
    files=[p for p in path.rglob('*') if p.is_file() and '.cache' not in p.parts]
    return dict(path=str(path),config=c,quant_groups={k:{**{a:b for a,b in v.items() if a!='targets'},'targets_count':len(v.get('targets',[]))} for k,v in quant.get('config_groups',{}).items()},
        repository_files=len(files),repository_bytes=sum(p.stat().st_size for p in files),
        tensor_count=len(tensors),payload_bytes=payload,index_metadata=index.get('metadata'),
        bytes_by_group=dict(groups),logical_parameters_by_group=dict(params),logical_parameter_total=sum(params.values()),
        layer_map={k:[i for i,v in enumerate(c.get('layers_block_type',[])) if v==k] for k in set(c.get('layers_block_type',[]))},
        quantization=quantization_report(path,quant,tensors),tensors=tensors)

def declared_quantization(path,quant):
    """Algorithm named by the checkpoint's own config files, if any."""
    if quant:
        return 'config.json quantization_config',quant.get('quant_algo') or quant.get('quant_method')
    hf=path/'hf_quant_config.json'
    if hf.exists():
        return 'hf_quant_config.json',json.loads(hf.read_text()).get('quantization',{}).get('quant_algo')
    return None,None

def infer_quantization(tensors):
    """Classify stored weights from header dtypes alone."""
    def has(name,dtype):return tensors.get(name,{}).get('dtype')==dtype
    weights=[n for n in tensors if n.endswith('.weight')]
    nvfp4=[n for n in weights if tensors[n]['dtype']=='U8' and has(n+'_scale','F8_E4M3') and has(n+'_scale_2','F32')]
    counts=collections.Counter(tensors[n]['dtype'] for n in weights if n not in nvfp4)
    return dict(nvfp4_packed_weights=len(nvfp4),other_weights_by_dtype=dict(sorted(counts.items())),
        scheme=('NVFP4 weight packing: U8 holds two 4-bit values, one F8_E4M3 weight_scale per 16 values, '
                'one F32 weight_scale_2 per matrix; activation precision is not recorded in tensor headers'
                if nvfp4 else 'no NVFP4-packed weights'))

def quantization_report(path,quant,tensors):
    source,algo=declared_quantization(path,quant)
    return dict(declared_by=source or 'not exposed: no quantization_config in config.json and no hf_quant_config.json',
        declared_algo=algo,inferred_from_headers=infer_quantization(tensors),
        runtime_note='Runtime naming is in the vLLM log, not here: on 2026-10-06 vLLM 0.27.1 reported ModelOpt NVFP4 and FP8 for the target and quant_algo=W4A16_NVFP4 for the DSpark draft (runs/57/dspark-01/server.log).')

def arithmetic(c):
    types=collections.Counter(c['layers_block_type']);d=c['hidden_size'];f=c['moe_intermediate_size']
    routed=types['moe']*c['n_routed_experts']*2*d*f
    shared=types['moe']*2*d*c['moe_shared_expert_intermediate_size']
    attention=types['attention']*2*d*c['head_dim']*(c['num_attention_heads']+c['num_key_value_heads'])
    embeddings=2*c['vocab_size']*d
    kv=2*types['attention']*c['num_key_value_heads']*c['head_dim']
    ssm=types['mamba']*c['mamba_num_heads']*c['mamba_head_dim']*c['ssm_state_size']*4
    conv=types['mamba']*(c['mamba_num_heads']*c['mamba_head_dim']+2*c['n_groups']*c['ssm_state_size'])*(c['conv_kernel']-1)*2
    return dict(routed=routed,shared=shared,attention_matrices=attention,embedding_and_head=embeddings,
        selected_routed=routed*c['num_experts_per_tok']//c['n_routed_experts'],
        fp8_kv_bytes_per_token=kv,kv_32k_bytes=kv*32768,kv_256k_bytes=kv*262144,
        single_sequence_ssm_bytes=ssm,single_sequence_conv_bytes=conv,
        caveat='Base target logical caches only; excludes alignment, prefix checkpoints, draft, speculative slots and allocator overhead')

def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out',default='work/chapters/ch57/checkpoint.json',help='relative paths resolve against the repository root')
    p.add_argument('--models',default=str(Path.home()/'data/models'))
    return p.parse_args(argv)

if __name__=='__main__':
    a=parse_args();models=Path(a.models)
    target=inspect(next((models/'nemotron35-lightning').iterdir()))
    draft=inspect(next((models/'nemotron35-lightning-dspark').iterdir()))
    target['arithmetic']=arithmetic(target['config'])
    out=Path(a.out);out=out if out.is_absolute() else ROOT/out
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps({'target':target,'draft':draft},indent=2)+'\n')
    for label,data in [('target',target),('draft',draft)]:
        print(label,json.dumps({k:v for k,v in data.items() if k not in ('tensors','config')},indent=2))
