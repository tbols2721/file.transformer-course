#!/usr/bin/env python3
"""Resumable local ASR. Parent downloads on CPU; each CUDA worker gets flock + timeout 900.

Use recordings you supply or have permission to reproduce. No credentials are read.
Dry run is offline and never imports torch, whisper, or yt_dlp. The completion JSON
is the resumability record; a filename or timestamp in Markdown is not sufficient.
"""
from __future__ import annotations
import argparse
import csv
import datetime as dt
import fcntl
import hashlib
import html
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from whisper_paths import out_dir  # noqa: E402
URL_RE = re.compile(r'https?://(?:www\.)?(?:youtube\.com/watch\?v=|youtu\.be/)([A-Za-z0-9_-]{11})(?![A-Za-z0-9_-])')
FIELDS = ['id', 'model', 'audio_seconds', 'wall_seconds', 'RTF', 'GPU_minutes']


def extract_url(text):
    match = URL_RE.search(text)
    if not match:
        raise ValueError('README has no supported YouTube URL')
    return f'https://www.youtube.com/watch?v={match[1]}', match[1]


def timestamp(seconds, milliseconds=False):
    total = round(float(seconds) * 1000) if milliseconds else int(float(seconds)) * 1000
    if total < 0:
        raise ValueError('negative timestamp')
    h, rest = divmod(total, 3600000)
    m, rest = divmod(rest, 60000)
    s, ms = divmod(rest, 1000)
    return f'{h:02d}:{m:02d}:{s:02d}' + (f'.{ms:03d}' if milliseconds else '')


def checked_segments(segments):
    previous = -1.0
    for segment in segments:
        start, end = float(segment['start']), float(segment['end'])
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start <= end and start >= previous):
            raise ValueError('invalid or out-of-order segment timestamps')
        previous = start
        text = re.sub(r'\s+', ' ', str(segment['text'])).strip()
        if text:
            yield dict(segment, start=start, end=end, text=text)


def segments_to_paragraphs(segments, window=60.0):
    """Group by fixed source-time bins; preserve repetitions for human review."""
    if window <= 0:
        raise ValueError('window must be positive')
    out, words, bucket, start = [], [], None, None
    for s in checked_segments(segments):
        b = int(s['start'] // window)
        if words and b != bucket:
            out.append(f'**[{timestamp(start)}]** ' + ' '.join(words))
            words = []
        if not words:
            start, bucket = s['start'], b
        words.append(s['text'])
    if words:
        out.append(f'**[{timestamp(start)}]** ' + ' '.join(words))
    return '\n\n'.join(out) + ('\n' if out else '')


def render_vtt(segments):
    cues = ['WEBVTT', '']
    for s in checked_segments(segments):
        cues.extend([f"{timestamp(s['start'], True)} --> {timestamp(s['end'], True)}", html.escape(s['text']), ''])
    return '\n'.join(cues) + '\n'


def wer(reference, hypothesis):
    """Word-level Levenshtein rate; no implicit normalization. Empty reference:
    both empty = 0, otherwise infinity (explicit convention, unlike jiwer 4).
    """
    ref, hyp = reference.split(), hypothesis.split()
    previous = list(range(len(hyp) + 1))
    for i, a in enumerate(ref, 1):
        current = [i]
        for j, b in enumerate(hyp, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (a != b)))
        previous = current
    return previous[-1] / len(ref) if ref else (0.0 if not hyp else math.inf)


def atomic_write(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp, path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def duration(path):
    r = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
                        '-of', 'default=noprint_wrappers=1:nokey=1', str(path)],
                       check=True, text=True, capture_output=True, timeout=60)
    seconds = float(r.stdout)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError('audio has no positive finite duration')
    return seconds


def append_tsv(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+', newline='') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0, 2)
        writer = csv.DictWriter(f, fieldnames=FIELDS, delimiter='\t')
        if f.tell() == 0:
            writer.writeheader()
        writer.writerow({k: row[k] for k in FIELDS})
        f.flush()
        os.fsync(f.fileno())


def download_command(url, audio_dir):
    return [sys.executable, '-m', 'yt_dlp', '--ignore-config', '--no-playlist',
            '-f', 'bestaudio', '-x', '--audio-format', 'm4a', '--sleep-requests', '3',
            '--sleep-interval', '30', '--max-sleep-interval', '60', '--limit-rate', '2M',
            '--retries', '5', '--retry-sleep', 'http:120', '--write-info-json',
            '--download-archive', str(audio_dir / 'download-archive.txt'),
            '-o', str(audio_dir / '%(id)s.%(ext)s'), url]


def download(url, vid, audio_dir, log_dir):
    target = audio_dir / f'{vid}.m4a'
    if target.is_file():
        duration(target)  # a corrupt cache is an error, not a successful download
        return target
    audio_dir.mkdir(parents=True, exist_ok=True)
    # Serialize network requests across independent batch invocations as well.
    with (audio_dir / '.download.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.is_file():
            duration(target)
            return target
        stopfile = audio_dir / '.http429-stop'
        if stopfile.exists():
            raise RuntimeError('HTTP 429 stop marker present; supply audio before resuming')
        cmd = download_command(url, audio_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        countfile = audio_dir / '.http429-count'
        errors = int(countfile.read_text()) if countfile.exists() else 0
        with (log_dir / f'download-{vid}.log').open('a') as log:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, bufsize=1)
            try:
                for line in proc.stdout:
                    log.write(line); log.flush()
                    print(line, end='', flush=True)
                    if re.search(r'(?:HTTP Error|HTTP error|HTTP.*?status)[ :]*429|Too Many Requests', line, re.I):
                        errors += 1
                        atomic_write(countfile, str(errors))
                        # Stop before yt-dlp can exhaust five retries on rate limiting.
                        if errors >= 2:
                            atomic_write(stopfile, f'{dt.datetime.now(dt.timezone.utc).isoformat()} {vid}\n')
                            proc.terminate()
                            break
                proc.wait(timeout=30)
            finally:
                if proc.poll() is None:
                    proc.kill(); proc.wait()
        if errors >= 2:
            raise RuntimeError('two HTTP 429 responses: downloads stopped; transfer audio from another machine')
        if proc.returncode or not target.is_file():
            raise RuntimeError(f'download failed ({proc.returncode}); inspect {log.name}')
    duration(target)
    return target


def complete(folder, vid, model, device, audio=None):
    marker = folder / 'transcript' / f'{vid}.complete.json'
    try:
        meta = json.loads(marker.read_text())
        if meta['model'] != model or meta['device'] != device:
            return False
        if audio is not None and audio.exists() and meta['audio_sha256'] != sha256(audio):
            return False
        return all((folder / name).is_file() and sha256(folder / name) == digest
                   for name, digest in meta['outputs'].items()) and len(meta['outputs']) == 3
    except (OSError, ValueError, KeyError, TypeError):
        return False


def transcribe_worker(a):
    """Only reached through the per-lecture lock wrapper in main."""
    import torch
    import whisper
    folder, audio = Path(a.worker_folder), Path(a.audio)
    folder.mkdir(parents=True, exist_ok=True)
    audio_seconds = duration(audio)
    t0 = time.perf_counter()
    cuda = a.device == 'cuda'
    if cuda and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but not available; CPU fallback is disabled')
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    model = whisper.load_model(a.model, device=a.device, download_root=str(Path(a.cache).expanduser()))
    result = model.transcribe(str(audio), fp16=cuda, language='en', task='transcribe',
                              verbose=False, condition_on_previous_text=False)
    if cuda:
        torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    metrics = {'id': a.video_id, 'model': a.model, 'audio_seconds': audio_seconds,
               'wall_seconds': wall, 'RTF': wall / audio_seconds, 'GPU_minutes': wall / 60 if cuda else 0,
               'peak_allocated_bytes': torch.cuda.max_memory_allocated() if cuda else 0}
    segments = list(checked_segments(result['segments']))
    if not segments:
        raise RuntimeError('empty transcript; no completion marker written')
    now = dt.datetime.now(dt.timezone.utc).date().isoformat()
    result['provenance'] = dict(metrics, source=a.url, date=now, device=a.device,
                                whisper_version=whisper.__version__, audio_sha256=sha256(audio),
                                condition_on_previous_text=False, language='en')
    tdir = folder / 'transcript'
    paths = [tdir / f'{a.video_id}.json', tdir / f'{a.video_id}.vtt', folder / 'transcript.md']
    header = (f'# Transcript — {folder.name}\n\nSource: {a.url} · model `openai-whisper/{a.model}` '
              f'on {now} (local automatic speech recognition). Private study copy; not for redistribution. '
              'Timestamps mark ~60 s paragraphs. Machine-generated; verify against the audio.\n\n')
    for path, content in zip(paths, [json.dumps(result, indent=2, ensure_ascii=False) + '\n',
                                     render_vtt(segments), header + segments_to_paragraphs(segments)]):
        atomic_write(path, content)
    # Metrics are written before the completion marker; parent reconciles its TSV from markers.
    marker = dict(result['provenance'], outputs={str(p.relative_to(folder)): sha256(p) for p in paths})
    atomic_write(tdir / f'{a.video_id}.complete.json', json.dumps(marker, indent=2) + '\n')
    print(json.dumps(metrics), flush=True)
    return 0


def reconcile_log(folders, path):
    """Regenerate successful rows from completion records: no duplicate rows after a crash."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        import io
        out = io.StringIO()
        writer = csv.DictWriter(out, fieldnames=FIELDS, delimiter='\t')
        writer.writeheader()
        for folder in folders:
            for marker in sorted((folder / 'transcript').glob('*.complete.json')):
                m = json.loads(marker.read_text())
                if complete(folder, m['id'], m['model'], m['device']):
                    writer.writerow({k: m[k] for k in FIELDS})
        atomic_write(path, out.getvalue())


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folders', type=Path, default=ROOT / 'courses/karpathy')
    p.add_argument('--audio-dir', type=lambda s: Path(s).expanduser(), default=Path.home() / 'data/karpathy_audio')
    p.add_argument('--model', default='turbo')
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    p.add_argument('--only', help='two digit prefix or complete folder name')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--local-only', action='store_true', help='never contact YouTube')
    p.add_argument('--log', type=Path, default=None,
                   help='table of completed lectures (default: <out>/whisper_log.tsv)')
    p.add_argument('--out', type=Path, default=None,
                   help='folder for logs and failure records (default: WHISPER_OUT or work/day0/whisper)')
    p.add_argument('--cache', default=str(Path.home() / '.cache/whisper'))
    p.add_argument('--worker-folder', help=argparse.SUPPRESS)
    p.add_argument('--audio', help=argparse.SUPPRESS)
    p.add_argument('--video-id', help=argparse.SUPPRESS)
    p.add_argument('--url', help=argparse.SUPPRESS)
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    # Reader files go to work/day0/whisper; the author names runs/whisper and runs/karpathy/whisper_log.tsv.
    a.out = out_dir() if a.out is None else a.out.expanduser().resolve()
    if a.log is None:
        a.log = a.out / 'whisper_log.tsv'
    if a.worker_folder:
        if a.device == 'cuda' and os.environ.get('WHISPER_GPU_LOCKED') != '1':
            raise RuntimeError('internal CUDA worker must be launched through gpu_run.py')
        # Internal entry point: do not invoke directly. Parent owns the file lock;
        # flock below owns the machine-wide GPU lock for this bounded subprocess.
        return transcribe_worker(a)
    all_folders = sorted(p for p in a.folders.iterdir() if p.is_dir() and re.match(r'^\d\d_', p.name))
    folders = [p for p in all_folders if not a.only or p.name == a.only or p.name.split('_')[0] == a.only]
    if not folders:
        raise ValueError('no matching lecture folders')
    if not a.dry_run:
        a.out.mkdir(parents=True, exist_ok=True)
    failures = 0
    for folder in folders:
        url, vid = extract_url((folder / 'README.md').read_text())
        audio = a.audio_dir / f'{vid}.m4a'
        if a.dry_run:
            print(f'{folder.name}\t{vid}\t{audio}\t{a.model}/{a.device}')
            continue
        tdir = folder / 'transcript'
        tdir.mkdir(exist_ok=True)
        with (tdir / '.asr.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if complete(folder, vid, a.model, a.device, audio):
                print(f'{folder.name}: complete, skip', flush=True)
                continue
            try:
                if a.local_only and not audio.is_file():
                    raise FileNotFoundError(f'local audio missing: {audio}')
                audio = download(url, vid, a.audio_dir, a.out)
                cmd = [sys.executable, str(Path(__file__).resolve()), '--worker-folder', str(folder.resolve()),
                       '--audio', str(audio.resolve()), '--video-id', vid, '--url', url,
                       '--model', a.model, '--device', a.device, '--cache', a.cache]
                if a.device == 'cuda':
                    cmd = [sys.executable, str(ROOT / 'code/nvidia/whisper/gpu_run.py'), f'lecture-{vid}', *cmd]
                else:
                    cmd = ['timeout', '--kill-after=10', '900', *cmd]
                with (a.out / f'asr-{vid}.log').open('a') as log:
                    r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT,
                                       env=dict(os.environ, OMP_NUM_THREADS='4', WHISPER_OUT=str(a.out)))
                if r.returncode:
                    raise RuntimeError(f'ASR exit {r.returncode}; inspect {log.name}')
                reconcile_log(all_folders, a.log)
                print(f'{folder.name}: completed', flush=True)
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as e:
                failures += 1
                record = {'time': dt.datetime.now(dt.timezone.utc).isoformat(), 'id': vid, 'error': str(e)}
                with (a.out / 'failures.jsonl').open('a') as log:
                    log.write(json.dumps(record) + '\n')
                print(f'{folder.name}: {e}', file=sys.stderr, flush=True)
                # Stop on rate limiting and CUDA failures rather than repeat them 25 times.
                if '429' in str(e) or 'ASR exit' in str(e):
                    break
    if not a.dry_run:
        reconcile_log(all_folders, a.log)
    print(f'listed={len(folders)} failures={failures}')
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
