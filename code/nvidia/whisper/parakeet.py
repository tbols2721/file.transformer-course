"""Parakeet on the short original recording. Reads <out>/audio/original.wav and writes
<out>/parakeet-result.json; <out> is work/day0/whisper unless WHISPER_OUT names another folder."""
import json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from whisper_paths import out_dir, shown


def paths(out=None):
    out=out_dir() if out is None else Path(out)
    return out/'audio/original.wav', out/'parakeet-result.json'


def main():
    audio,target=paths()
    if not audio.is_file():
        raise SystemExit(f'audio not found: {shown(audio)}. Run code/nvidia/whisper/audio_lab.py first.')
    import torch
    start=time.perf_counter()
    import nemo.collections.asr as asr
    model=asr.models.ASRModel.from_pretrained(model_name='nvidia/parakeet-tdt-0.6b-v2')
    model=model.to('cuda')
    torch.cuda.synchronize()
    loaded=time.perf_counter()
    result=model.transcribe([str(audio)])
    torch.cuda.synchronize()
    end=time.perf_counter()
    out={'model':'nvidia/parakeet-tdt-0.6b-v2','load_s':loaded-start,'asr_s':end-loaded,'result':[str(x) for x in result]}
    target.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out))


if __name__=='__main__': main()
