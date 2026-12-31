"""CPU-only checks for lifecycle syntax, SSE parsing, validation and arithmetic."""
import json
from pathlib import Path
import subprocess
import sys
import pytest
sys.path.insert(0,str(Path(__file__).parent))
from nemotron_client import parse_stream
from validate_nemotron import check_single_call
from bench_nemotron import validate_measurement
from inspect_checkpoint import arithmetic

HERE=Path(__file__).parent

def stream(*events,done=True):
    lines=[('data: '+json.dumps(e)+'\n').encode() for e in events]
    if done:lines.append(b'data: [DONE]\n')
    return lines

@pytest.mark.parametrize('script',sorted(HERE.glob('*.sh')))
def test_shell_syntax(script):
    subprocess.run(['bash','-n',str(script)],check=True)

@pytest.mark.parametrize('key',['reasoning','reasoning_content'])
def test_stream_separates_reasoning_and_answer(key):
    r=parse_stream(stream({'choices':[{'delta':{key:'think'},'finish_reason':None}]},
        {'choices':[{'delta':{'content':'42'},'finish_reason':'stop'}]},
        {'choices':[],'usage':{'completion_tokens':3}}))
    assert r['content']=='42' and r['reasoning']=='think'
    assert r['usage']['completion_tokens']==3 and r['ttft_s'] is not None

@pytest.mark.parametrize('events,done',[
    ([{'choices':[{'delta':{'content':'hi'},'finish_reason':'stop'}]}],False),
    ([{'choices':[{'delta':{'content':'hi'}}]}],True),
])
def test_stream_rejects_missing_completion(events,done):
    with pytest.raises(ValueError):parse_stream(stream(*events,done=done))

def test_stream_api_error():
    with pytest.raises(RuntimeError):parse_stream(stream({'error':'broken'}))

def fixture(finish='stop',args=None,copies=1):
    call={'id':'call_1','function':{'name':'add','arguments':json.dumps({'a':17,'b':25} if args is None else args)}}
    return {'choices':[{'finish_reason':finish,'message':{'tool_calls':[call]*copies}}]}

@pytest.mark.parametrize('finish',['stop','tool_calls'])
def test_single_call_accepts_named_stop(finish):
    assert check_single_call(fixture(finish))['id']=='call_1'

@pytest.mark.parametrize('kw',[{'finish':'length'},{'copies':2},{'copies':0},
    {'args':{'a':True,'b':25}},{'args':{'x':17,'b':25}},{'args':{'a':17,'b':24}}])
def test_single_call_rejects_bad_contract(kw):
    with pytest.raises(ValueError):check_single_call(fixture(**kw))

def test_benchmark_uses_usage_not_chunk_count():
    row=dict(reasoning='',content='a whole paragraph',ttft_s=.1,elapsed_s=2,
             finish_reason='length',usage={'completion_tokens':256})
    assert validate_measurement(row)==128
    row['usage']['completion_tokens']=255
    with pytest.raises(ValueError):validate_measurement(row)

def test_cache_arithmetic_separates_length_dependent_and_fixed_state():
    c=dict(layers_block_type=['mamba','moe','attention'],hidden_size=8,
        moe_intermediate_size=4,n_routed_experts=2,moe_shared_expert_intermediate_size=4,
        num_attention_heads=2,num_key_value_heads=1,head_dim=4,vocab_size=16,num_experts_per_tok=1,
        mamba_num_heads=2,mamba_head_dim=4,ssm_state_size=2,n_groups=1,conv_kernel=4)
    a=arithmetic(c)
    assert a['routed']==128 and a['selected_routed']==64
    assert a['fp8_kv_bytes_per_token']==8 and a['single_sequence_ssm_bytes']==64
    assert a['kv_256k_bytes']==8*a['kv_32k_bytes']

# --- Output locations: reader runs never write the author's runs/57/ evidence by default.
import summarize
from inspect_checkpoint import infer_quantization,declared_quantization,quantization_report
from inspect_checkpoint import parse_args as inspect_args
REPO=HERE.parents[1]
LAUNCHER=HERE/'start_nemotron.sh'

def paths(*args,env=None):
    import os
    r=subprocess.run(['bash',str(LAUNCHER),'--print-paths',*args],capture_output=True,text=True,
                     env={**os.environ,**(env or {})})
    return r.returncode,dict(line.split('=',1) for line in r.stdout.splitlines() if '=' in line),r.stdout

def test_launcher_defaults_to_research_runs():
    rc,p,_=paths('32k','none','pytest-label',env={'RUN_ROOT':'','CACHE_DIR':''})
    assert rc==0
    assert p['REPORT_DIR']==str(REPO/'work/chapters/ch57/runs/pytest-label')
    assert p['CACHE_DIR']==str(REPO/'runs/57/cache') and p['EXISTS']=='no'

def test_launcher_run_root_reproduces_reference_location():
    rc,p,_=paths('32k','dspark','dspark-01',env={'RUN_ROOT':'runs/57'})
    assert rc==0 and p['REPORT_DIR']==str(REPO/'runs/57/dspark-01') and p['EXISTS']=='yes'
    rc,p,_=paths('32k','dspark','x',env={'RUN_ROOT':'/tmp/abs','CACHE_DIR':'/tmp/c'})
    assert p['REPORT_DIR']=='/tmp/abs/x' and p['CACHE_DIR']=='/tmp/c'

@pytest.mark.parametrize('args',[('32k','dspark','bad/label'),('64k','dspark','ok'),('32k','eagle','ok')])
def test_launcher_rejects_bad_arguments(args):
    rc,_,_=paths(*args)
    assert rc==2

def test_launcher_keeps_cleanup_margin():
    s=LAUNCHER.read_text()
    assert '--kill-after=45 600' in s and '< 550' in s and 'remaining=$(( 570 -' in s
    assert 600-570>=30
    assert 'runs/57/manual-stop' not in (HERE/'stop.sh').read_text()

def test_summarize_arguments():
    a=summarize.parse_args([])
    assert a.labels==['dspark-01','none-01','dspark-followup'] and a.runs_dir=='runs/57'
    assert a.out=='work/chapters/ch57/summary.json'
    assert summarize.parse_args(['--labels','a,b,']).labels==['a','b']

def test_summarize_reproduces_committed_file():
    committed=(REPO/'runs/57/summary.json').read_text()
    a=summarize.parse_args(['--labels','dspark-followup,none-01,dspark-01'])
    assert json.dumps(summarize.summarize(a),indent=2)+'\n'==committed
    assert summarize.summarize(summarize.parse_args([]))==json.loads(committed)

def test_summarize_rejects_two_runs_of_one_mode():
    with pytest.raises(SystemExit):
        summarize.summarize(summarize.parse_args(['--labels','dspark-01,dspark-01']))

def test_inspect_default_output():
    assert inspect_args([]).out=='work/chapters/ch57/checkpoint.json'

def test_draft_quantization_inferred_from_committed_headers():
    c=json.loads((REPO/'runs/57/checkpoint.json').read_text())
    d=infer_quantization(c['draft']['tensors']);t=infer_quantization(c['target']['tensors'])
    assert d['nvfp4_packed_weights']==20 and d['other_weights_by_dtype']=={'BF16':52}
    assert t['nvfp4_packed_weights']==c['target']['quant_groups']['group_1']['targets_count']

def test_quantization_declared_sources(tmp_path):
    tensors={'w.weight':{'dtype':'U8'},'w.weight_scale':{'dtype':'F8_E4M3'},'w.weight_scale_2':{'dtype':'F32'}}
    r=quantization_report(tmp_path,{},tensors)
    assert r['declared_by'].startswith('not exposed') and r['declared_algo'] is None
    assert r['inferred_from_headers']['nvfp4_packed_weights']==1
    (tmp_path/'hf_quant_config.json').write_text(json.dumps({'quantization':{'quant_algo':'W4A16_NVFP4'}}))
    assert declared_quantization(tmp_path,{})==('hf_quant_config.json','W4A16_NVFP4')
