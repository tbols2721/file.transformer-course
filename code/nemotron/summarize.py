"""Derive chapter tables from preserved raw responses and telemetry.

Default: read the reference runs in runs/57/ and write work/chapters/ch57/summary.json,
so the committed evidence is never rewritten. Reproduce the committed file with
  summarize.py --out runs/57/summary.json --labels dspark-followup,none-01,dspark-01
Summarize your own runs with
  summarize.py --runs-dir work/chapters/ch57/runs --labels my-none-01,my-dspark-01 \
      --power-timezone America/Chicago \
      --out work/chapters/ch57/my-summary.json

Power CSV timestamps use the collection machine's wall clock. The archived
runs/57/REPORT.md records America/Chicago; set --power-timezone to the collection
machine's IANA timezone for other runs, independently of this machine's timezone.
The zone must be UTC or an Area/Location key of the IANA database (America/Chicago,
Europe/Berlin, Etc/GMT+6). Single-word names (localtime, posixrules, Factory, EST,
CST6CDT), posix/ and right/ keys, and file paths are rejected.
A power window that matches no sample stops with an error that names the zone in use.
In the hour that a clock change repeats (autumn), a timestamp is read as its first
occurrence, so a window in the second occurrence matches no sample.
"""
import argparse,csv,datetime,json,statistics
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
ROOT=Path(__file__).resolve().parents[2]
MODES=('dspark','none')

def metrics(p):
    values={}
    for line in p.read_text().splitlines():
        if line.startswith('#') or not line.strip():continue
        key,value=line.rsplit(' ',1);name=key.split('{')[0]
        values[name]=values.get(name,0)+float(value)
    return values

def resolve(path):
    path=Path(path)
    return path if path.is_absolute() else ROOT/path

def power_zone(name):
    """UTC or an Area/Location key. Refuses names whose meaning depends on the analysis machine."""
    if name!='UTC' and ('/' not in name or name.split('/')[0] in ('posix','right')):
        raise ValueError(name)
    return ZoneInfo(name)

def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs-dir',default='runs/57',help='directory holding the labelled run directories')
    p.add_argument('--labels',default='dspark-01,none-01,dspark-followup',
                   help='comma list of run labels; order sets the lifecycle_seconds order')
    p.add_argument('--checkpoint',default='runs/57/checkpoint.json',help='inspector output used for arithmetic')
    p.add_argument('--out',default='work/chapters/ch57/summary.json')
    p.add_argument('--power-timezone',default='America/Chicago',
                   help='IANA timezone of power CSV timestamps: UTC or an Area/Location key '
                        '(archive: America/Chicago)')
    a=p.parse_args(argv)
    try:a.power_timezone=power_zone(a.power_timezone)
    except (ZoneInfoNotFoundError, ValueError, OSError):
        p.error('--power-timezone must be UTC or an installed IANA Area/Location key such as America/Chicago')
    a.labels=[x for x in a.labels.split(',') if x]
    if not a.labels:p.error('--labels needs at least one label')
    return a

def power(path,start,end,tolerant,timezone):
    samples=[];rows=inside=0;first=last=None
    for r in csv.DictReader(path.open()):
        # replace() reads a repeated autumn hour as its first occurrence (fold=0).
        t=datetime.datetime.strptime(r['timestamp'].strip(),'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=timezone).timestamp()
        rows+=1;last=r['timestamp'].strip().split('.')[0]
        if first is None:first=last
        if start<=t<=end:
            inside+=1
            try:samples.append(float(r[' power.draw [W]'].strip().split()[0]))
            except ValueError:
                if not tolerant:raise
    if not samples:
        # Stop here: an empty window is the sign of a wrong zone, not a measurement of 0 samples.
        stamp=lambda e:datetime.datetime.fromtimestamp(e,timezone).strftime('%Y/%m/%d %H:%M:%S')
        span=f'{first} to {last}' if rows else 'no rows'
        reason=(f'{inside} rows are inside the window but none holds a numeric power value' if inside
                else f'the file covers {span} when read in that zone')
        raise SystemExit(f'No power sample in {path} matches the window {stamp(start)} to {stamp(end)} '
            f'(--power-timezone {timezone.key}): {reason}. Set --power-timezone to the IANA zone of the '
            f'machine that recorded power.csv.')
    return samples

def benchmark_row(p,mode,timezone):
    b=json.loads((p/'benchmark.json').read_text());v=json.loads((p/'validation.json').read_text())
    row={k:b[k] for k in ('summary','overall_delivered_tps','median_ttft_s')}
    row['checks']=[{'name':r['name'],'passed':r['passed'],'seconds':r['elapsed_s']} for r in v['tests']]
    r=next(r for r in v['tests'] if r['name']=='long_context_recall')
    row['recall']=dict(prompt_tokens=r['response']['api_response']['usage']['prompt_tokens'],seconds=r['elapsed_s'],metrics=r['response']['server_metric_deltas'])
    before=metrics(p/'metrics-prebench.txt');after=metrics(p/'metrics-postbench.txt')
    deltas={k:after[k]-before.get(k,0) for k in after if k.startswith('vllm:spec_decode') and k.endswith('_total')}
    row['speculative_counter_deltas_including_warmup']=deltas
    if mode=='dspark':
        row['draft_acceptance_fraction']=deltas['vllm:spec_decode_num_accepted_tokens_total']/deltas['vllm:spec_decode_num_draft_tokens_total']
        row['mean_accepted_plus_bonus']=1+deltas['vllm:spec_decode_num_accepted_tokens_total']/deltas['vllm:spec_decode_num_drafts_total']
    window=json.loads((p/'bench-window.json').read_text())
    powers=power(p/'power.csv',window['start_epoch'],window['end_epoch'],tolerant=True,timezone=timezone)
    row['benchmark_power']={'scope':'one-second GPU telemetry across benchmark including warm-up and prefill; not isolated decode or wall power',
        'samples':len(powers),'mean_W':statistics.mean(powers) if powers else None,'max_W':max(powers) if powers else None}
    return row

def summarize(a):
    runs=resolve(a.runs_dir);dirs=[runs/label for label in a.labels]
    missing=[str(d) for d in dirs if not d.is_dir()]
    if missing:raise SystemExit(f'Missing run directories: {missing}')
    by_mode={}
    for d in dirs:
        if (d/'benchmark.json').exists():
            mode=json.loads((d/'benchmark.json').read_text())['mode']
            if mode in by_mode:raise SystemExit(f'Two benchmark runs for mode {mode}: {by_mode[mode].name}, {d.name}')
            by_mode[mode]=d
    result={}
    for mode in MODES:
        if mode in by_mode:result[mode]=benchmark_row(by_mode[mode],mode,a.power_timezone)
    if len(result)==2:result['dspark_speedup']=result['dspark']['overall_delivered_tps']/result['none']['overall_delivered_tps']
    x=json.loads(resolve(a.checkpoint).read_text());t=x['target']
    result['arithmetic_extra']={'nvfp4_example_value_bytes':16*4//8,'example_with_one_byte_scale':16*4//8+1,
        'target_repository_GB':t['repository_bytes']/1e9,'target_payload_GiB':t['payload_bytes']/2**30,
        'core_count_without_mtp':t['logical_parameter_total']-t['logical_parameters_by_group']['mtp'],
        'total_repository_GB':(t['repository_bytes']+x['draft']['repository_bytes'])/1e9,
        'kv32_MiB':t['arithmetic']['kv_32k_bytes']/2**20,'kv256_MiB':t['arithmetic']['kv_256k_bytes']/2**20,
        'lora_example_parameters':8*(2688+4096),'query_projection_parameters':2688*4096}
    followups=[d for d in dirs if (d/'decode-window.json').exists()]
    if len(followups)>1:raise SystemExit('More than one decode-window follow-up in --labels')
    for p in followups:
        w=json.loads((p/'decode-window.json').read_text())
        samples=power(p/'power.csv',w['first_content_epoch'],w['end_epoch'],tolerant=False,timezone=a.power_timezone)
        result['decode_power_followup']={'samples':len(samples),'mean_W':statistics.mean(samples),
            'max_W':max(samples),'completion_tokens':w['response']['usage']['completion_tokens'],
            'ttft_s':w['response']['ttft_s'],'elapsed_s':w['response']['elapsed_s'],
            'scope':'GPU telemetry after first content until completed stream; host local wall clock'}
    result['lifecycle_seconds']={}
    for d in dirs:
        lifecycle=d/'lifecycle.txt'
        if not lifecycle.exists():continue
        for line in lifecycle.read_text().splitlines():
            if line.startswith('STOP'):
                result['lifecycle_seconds'][d.name]=int(line.split('elapsed_seconds=')[1].split()[0])
    result['total_gpu_owned_minutes']=sum(result['lifecycle_seconds'].values())/60
    return result

def main(argv=None):
    a=parse_args(argv);result=summarize(a)
    out=resolve(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    return result

if __name__=='__main__':main()
