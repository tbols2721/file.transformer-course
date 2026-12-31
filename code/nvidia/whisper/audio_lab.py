#!/usr/bin/env python3
"""Original synthetic speech, CPU audio experiments and reproducible figures.

Audio and JSON go to work/day0/whisper/audio and the two figures to work/day0/whisper/figures.
WHISPER_OUT names another output folder; WHISPER_FIG names another figure folder
(the lesson's tracked figures: WHISPER_FIG=tutorial/figures/day0).
"""
from pathlib import Path
import subprocess
import sys
import json
import wave
import numpy as np
import torch
import whisper
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'code/nvidia'))
from whisper_paths import fig_dir, out_dir, shown
OUT = out_dir() / 'audio'
OUT.mkdir(parents=True, exist_ok=True)
FIG = fig_dir()
FIG.mkdir(parents=True, exist_ok=True)
receipts = []

def run(args):
    r = subprocess.run(args, capture_output=True, text=True, check=True, timeout=120)
    receipts.append({'command': args, 'stdout': r.stdout, 'stderr': r.stderr, 'exit': r.returncode})
    return r.stdout

text = ('This is an original recording for a speech recognition experiment. '
        'A microphone measures changing air pressure. A computer stores samples of that signal. '
        'The sampling rate tells us how many measurements occur each second. '
        'A spectrogram shows how energy changes across time and frequency. '
        'The model predicts words, but a fluent sentence can still be wrong. '
        'We preserve the original audio and check the timestamps before trusting a transcript. '
        'A scientific comparison needs the same input, a clear metric, and repeated measurements. '
        'Speed on synthetic speech does not establish accuracy on a real lecture. ')
(OUT/'original.txt').write_text(text)
run(['ffmpeg','-y','-hide_banner','-loglevel','error','-f','lavfi','-i',
     f'flite=textfile={OUT}/original.txt:voice=slt','-ar','16000','-ac','1',str(OUT/'original.wav')])
run(['ffmpeg','-y','-hide_banner','-loglevel','error','-stream_loop','-1','-i',str(OUT/'original.wav'),'-t','600','-c:a','pcm_s16le',str(OUT/'ten_minutes.wav')])
base = ['ffmpeg','-y','-hide_banner','-loglevel','error']
run(base+['-i',str(OUT/'original.wav'),'-t','10','-ar','16000','-ac','1',str(OUT/'ten_seconds.wav')])
run(base+['-i',str(OUT/'original.wav'),'-c:a','aac','-b:a','128k',str(OUT/'original.m4a')])
run(base+['-i',str(OUT/'original.m4a'),'-map','0:a:0','-c:a','copy',str(OUT/'copy.m4a')])
run(base+['-i',str(OUT/'original.m4a'),'-ar','16000','-ac','1','-c:a','pcm_s16le',str(OUT/'decoded.wav')])
run(base+['-ss','2','-i',str(OUT/'original.wav'),'-t','3',str(OUT/'trim.wav')])
(OUT/'concat.txt').write_text("file 'trim.wav'\nfile 'trim.wav'\n")
run(base+['-f','concat','-safe','1','-i',str(OUT/'concat.txt'),'-c','copy',str(OUT/'concat.wav')])
run(['ffmpeg','-y','-hide_banner','-i',str(OUT/'original.wav'),'-af','loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json','-ar','16000',str(OUT/'normalized.wav')])
run(['ffmpeg','-hide_banner','-i',str(OUT/'original.wav'),'-af','silencedetect=noise=-40dB:d=0.3','-f','null','-'])
run(base+['-i',str(OUT/'original.wav'),'-af','atempo=1.25',str(OUT/'faster.wav')])
run(base+['-i',str(OUT/'original.wav'),'-c:a','flac',str(OUT/'original.flac')])
run(base+['-i',str(OUT/'original.wav'),'-c:a','libopus','-b:a','64k',str(OUT/'original.webm')])
run(base+['-f','lavfi','-i','anullsrc=r=16000:cl=mono','-t','60',str(OUT/'silence.wav')])
probe = run(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(OUT/'original.m4a')])
(OUT/'ffprobe.json').write_text(probe)
x = whisper.load_audio(str(OUT/'ten_seconds.wav'))  # (samples,)
t = np.arange(len(x)) / 16000
wave_tensor = torch.from_numpy(x)  # (samples,)
spectrum = torch.stft(wave_tensor,400,160,window=torch.hann_window(400),return_complex=True)  # (201, frames)
power = spectrum.abs().square().numpy()  # (201, frames)
mel80 = whisper.log_mel_spectrogram(wave_tensor,n_mels=80)  # (80,1000)
mel128 = whisper.log_mel_spectrogram(wave_tensor,n_mels=128)  # (128,1000)
fig, axes = plt.subplots(3,1,figsize=(11,8),layout='constrained')
axes[0].plot(t,x,linewidth=.4); axes[0].set(title='Original synthetic speech: waveform',ylabel='Amplitude',xlabel='Time (s)')
axes[1].imshow(10*np.log10(power+1e-10),origin='lower',aspect='auto',extent=[0,10,0,8000],cmap='magma'); axes[1].set(title='STFT power: 400-sample Hann window, 160-sample hop',ylabel='Frequency (Hz)',xlabel='Time (s)')
axes[2].imshow(mel128.numpy(),origin='lower',aspect='auto',extent=[0,10,0,128],cmap='magma'); axes[2].set(title='Whisper large-v3 / turbo: 128 log-mel bins',ylabel='Mel bin',xlabel='Time (s)')
fig.savefig(FIG/'whisper_audio.png',dpi=150); plt.close(fig)
fig, ax = plt.subplots(figsize=(9,3),layout='constrained')
ax.plot(t[:160],x[:160],'.-'); ax.set(xlabel='Time (s)',ylabel='Amplitude',title='First 10 ms: samples are discrete measurements')
fig.savefig(FIG/'whisper_samples.png',dpi=150); plt.close(fig)
metrics = dict(samples=len(x),sample_rate=16000,duration=len(x)/16000,nyquist_hz=8000,
               window_ms=400/16000*1000,hop_ms=160/16000*1000,fft_spacing_hz=16000/400,
               stft_shape=list(spectrum.shape),mel80_shape=list(mel80.shape),mel128_shape=list(mel128.shape),
               rms=float(np.sqrt(np.mean(x*x))),peak=float(abs(x).max()),pcm_bytes_per_hour=16000*2*3600)
(OUT/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
(OUT/'commands.json').write_text(json.dumps(receipts,indent=2)+'\n')
print(json.dumps(metrics,indent=2))
print(f'Saved {shown(FIG)}/whisper_audio.png and whisper_samples.png')
