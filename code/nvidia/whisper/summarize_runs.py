"""Regenerate comparison/ledger summaries from the saved actual results.

Reads <out>/comparisons/*.json and <out>/gpu-jobs.jsonl and writes <out>/comparison.md and
<out>/summary.json, where <out> is work/day0/whisper unless WHISPER_OUT names another folder.
"""
import json,statistics,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'code/nvidia'))
from whisper_paths import out_dir, shown


def main(out=None,lectures=ROOT/'courses/karpathy'):
    out=out_dir() if out is None else Path(out)
    rows=[]
    for name in ['medium','turbo-1','turbo-2','turbo-3','large-v3']:
        p=out/'comparisons'/f'{name}.json'
        if p.exists(): rows.append(json.loads(p.read_text())['metrics'])
    repeats=[r['RTF'] for r in rows if r['model']=='turbo']
    if len(repeats)<2 or not (out/'gpu-jobs.jsonl').exists():
        raise SystemExit(f'{shown(out)} holds {len(repeats)} turbo result(s); the summary needs at least two '
                         'comparisons/turbo-N.json files and gpu-jobs.jsonl. Run the benchmark through gpu_run.py first.')
    table=['| Model / repeat | Audio s | Load s | ASR s | RTF | Peak torch allocated GiB | Caption WER |','|---|---:|---:|---:|---:|---:|---|']
    for r in rows:
        table.append(f"| {r['name']} | {r['audio_seconds']:.0f} | {r['load_seconds']:.3f} | {r['asr_seconds']:.3f} | {r['RTF']:.5f} | {r['peak_allocated_bytes']/2**30:.3f} | unverified |")
    (out/'comparison.md').write_text('\n'.join(table)+'\n')
    jobs=[json.loads(x) for x in (out/'gpu-jobs.jsonl').read_text().splitlines()]
    summary=dict(synthetic_turbo_rtf_mean=statistics.mean(repeats),synthetic_turbo_rtf_median=statistics.median(repeats),
                 synthetic_turbo_rtf_stdev=statistics.stdev(repeats),synthetic_turbo_rtf_min=min(repeats),synthetic_turbo_rtf_max=max(repeats),
                 metered_gpu_job_minutes=sum(r['gpu_minutes'] for r in jobs),sampled_board_wh=sum(r['sampled_board_wh'] or 0 for r in jobs),
                 energy_jobs_without_samples=sum(r['sampled_board_wh'] is None for r in jobs))
    lecture_rows=[]
    for path in Path(lectures).glob('[0-9][0-9]_*/transcript/*.complete.json'):
        lecture_rows.append(json.loads(path.read_text()))
    summary.update(lecture_completed=len(lecture_rows),lecture_audio_hours=sum(r['audio_seconds'] for r in lecture_rows)/3600,
                   lecture_gpu_minutes=sum(r['GPU_minutes'] for r in lecture_rows),
                   lecture_mean_rtf=statistics.mean(r['RTF'] for r in lecture_rows) if lecture_rows else None)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('\n'.join(table)); print(json.dumps(summary,indent=2))
    print(f'wrote {shown(out/"comparison.md")} and {shown(out/"summary.json")}')


if __name__=='__main__': main()
