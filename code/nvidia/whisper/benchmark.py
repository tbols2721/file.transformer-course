#!/usr/bin/env python3
"""A bounded worker; invoke only through gpu_run.py (or flock + timeout 900).

Reads <out>/audio/ten_minutes.wav and writes <out>/comparisons/<name>.json, where <out> is
work/day0/whisper unless --out or WHISPER_OUT names another folder.
"""
import argparse
import json
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from whisper_paths import out_dir, shown


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',default='turbo')
    p.add_argument('--out',type=Path,default=None,help='output folder (default: WHISPER_OUT or work/day0/whisper)')
    p.add_argument('--audio',default=None,help='default: <out>/audio/ten_minutes.wav, made by audio_lab.py')
    p.add_argument('--model-cache',default=None,help='checkpoint folder (default: <out>/model-cache)')
    p.add_argument('--name',default='turbo-1')
    p.add_argument('--previous',action='store_true')
    p.add_argument('--beam',type=int)
    a=p.parse_args(argv)
    a.out=out_dir() if a.out is None else a.out.expanduser().resolve()
    if a.audio is None: a.audio=str(a.out/'audio/ten_minutes.wav')
    if a.model_cache is None: a.model_cache=str(a.out/'model-cache')
    return a


def main(argv=None):
    a=parse_args(argv)
    if not Path(a.audio).is_file():
        raise SystemExit(f'audio not found: {shown(a.audio)}. Run code/nvidia/whisper/audio_lab.py first, or pass --audio.')
    import torch
    import whisper
    torch.set_num_threads(4)
    start=time.perf_counter()
    model=whisper.load_model(a.model,device='cuda',download_root=a.model_cache)
    torch.cuda.synchronize()
    loaded=time.perf_counter()
    audio=whisper.load_audio(a.audio)  # (samples,)
    torch.cuda.reset_peak_memory_stats()
    opts=dict(language='en',task='transcribe',fp16=True,verbose=False,
              condition_on_previous_text=a.previous,temperature=0.0)
    if a.beam: opts['beam_size']=a.beam
    result=model.transcribe(audio,**opts)
    torch.cuda.synchronize()
    end=time.perf_counter()
    metrics=dict(model=a.model,name=a.name,source=shown(a.audio),kind='original synthetic speech',
                 audio_seconds=len(audio)/16000,load_seconds=loaded-start,asr_seconds=end-loaded,
                 wall_seconds=end-start,RTF=(end-loaded)/(len(audio)/16000),
                 GPU_minutes=(end-start)/60,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                 n_mels=model.dims.n_mels,decoder_layers=model.dims.n_text_layer,
                 segments=len(result['segments']),condition_on_previous_text=a.previous,beam=a.beam)
    result['metrics']=metrics
    (a.out/'comparisons').mkdir(parents=True,exist_ok=True)
    (a.out/'comparisons'/f'{a.name}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(metrics),flush=True)


if __name__=='__main__': main()
