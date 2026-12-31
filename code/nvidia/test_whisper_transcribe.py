"""CPU/offline contract tests: no models, network or CUDA calls."""
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import pytest

SCRIPT = Path(__file__).with_name('whisper_transcribe.py')
spec = importlib.util.spec_from_file_location('whisper_transcribe', SCRIPT)
w = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w)


def test_first_url():
    assert w.extract_url('# Notes\n[lecture](https://youtu.be/VMj-3S1tku0?t=5)\nhttps://www.youtube.com/watch?v=PaCmpygFfXo')[1] == 'VMj-3S1tku0'
    with pytest.raises(ValueError):
        w.extract_url('no source')


def test_render_boundaries_and_preserve_repetition():
    segments = [dict(start=0,end=2,text='  First  sentence. '), dict(start=59,end=61,text='Repeat.'),
                dict(start=60,end=63,text='Repeat.'), dict(start=3601,end=3603,text='Later.')]
    text = w.segments_to_paragraphs(segments)
    assert text == '**[00:00:00]** First sentence. Repeat.\n\n**[00:01:00]** Repeat.\n\n**[01:00:01]** Later.\n'
    assert w.segments_to_paragraphs([]) == ''


def test_bad_timestamps():
    for start, end in [(-1, 0), (2, 1), (float('nan'), 3)]:
        with pytest.raises(ValueError):
            w.segments_to_paragraphs([dict(start=start, end=end, text='bad')])


def test_vtt_escaping_rounding():
    vtt = w.render_vtt([dict(start=59.9999,end=61,text='a < b & c')])
    assert '00:01:00.000 --> 00:01:01.000' in vtt
    assert 'a &lt; b &amp; c' in vtt


@pytest.mark.parametrize('ref,hyp,score', [('a b c','a x c',1/3),('a b','a b c',.5),('a b','a',.5),('', '',0),('', 'a',math.inf),('a','x y z',3)])
def test_wer(ref,hyp,score):
    assert w.wer(ref,hyp) == score


def test_dry_run_offline_and_no_mutation(tmp_path):
    f = tmp_path / '01_fixture'
    f.mkdir()
    (f / 'README.md').write_text('https://www.youtube.com/watch?v=VMj-3S1tku0')
    r = subprocess.run([sys.executable,str(SCRIPT),'--folders',str(tmp_path),'--only','01','--dry-run'], text=True,capture_output=True)
    assert r.returncode == 0
    assert '01_fixture\tVMj-3S1tku0' in r.stdout
    assert list(f.iterdir()) == [f / 'README.md']
    assert not (tmp_path / 'whisper_log.tsv').exists()


def test_complete_requires_matching_hashes(tmp_path):
    folder = tmp_path / '01_fixture'
    td = folder / 'transcript'
    td.mkdir(parents=True)
    outputs = {'transcript.md':'hello','transcript/VMj-3S1tku0.json':'{}','transcript/VMj-3S1tku0.vtt':'WEBVTT'}
    for name, content in outputs.items():
        (folder / name).write_text(content)
    m = dict(model='turbo',device='cuda',outputs={name:w.sha256(folder/name) for name in outputs})
    (td/'VMj-3S1tku0.complete.json').write_text(json.dumps(m))
    assert w.complete(folder,'VMj-3S1tku0','turbo','cuda')
    assert not w.complete(folder,'VMj-3S1tku0','medium','cuda')
    (folder/'transcript.md').write_text('changed')
    assert not w.complete(folder,'VMj-3S1tku0','turbo','cuda')


def test_download_policy(tmp_path):
    args = w.download_command('https://youtu.be/VMj-3S1tku0',tmp_path)
    assert '--ignore-config' in args and '--no-playlist' in args
    for flag,val in [('--sleep-requests','3'),('--sleep-interval','30'),('--max-sleep-interval','60'),('--limit-rate','2M'),('--retries','5'),('--retry-sleep','http:120')]:
        assert args[args.index(flag)+1] == val


def test_rate_limit_stops_after_two_responses(tmp_path, monkeypatch):
    class FakeProcess:
        def __init__(self, *args, **kwargs):
            self.stdout = iter(['ERROR: HTTP Error 429: Too Many Requests\n'] * 3)
            self.returncode = None
            self.terminated = False
        def terminate(self):
            self.terminated = True
            self.returncode = -15
        def wait(self, timeout=None):
            return self.returncode
        def poll(self):
            return self.returncode
        def kill(self):
            self.returncode = -9
    made = []
    def factory(*args, **kwargs):
        p = FakeProcess(); made.append(p); return p
    monkeypatch.setattr(w.subprocess, 'Popen', factory)
    with pytest.raises(RuntimeError, match='two HTTP 429'):
        w.download('https://youtu.be/VMj-3S1tku0','VMj-3S1tku0',tmp_path/'audio',tmp_path/'logs')
    assert made[0].terminated
    assert (tmp_path/'audio/.http429-count').read_text() == '2'
    assert (tmp_path/'audio/.http429-stop').exists()
    assert (tmp_path/'logs/download-VMj-3S1tku0.log').read_text().count('HTTP Error 429') == 2
    with pytest.raises(RuntimeError, match='stop marker'):
        w.download('https://youtu.be/PaCmpygFfXo','PaCmpygFfXo',tmp_path/'audio',tmp_path/'logs')
    assert len(made) == 1


def test_marker_reconciliation_is_idempotent(tmp_path):
    folder = tmp_path / '01_fixture'; td = folder/'transcript'; td.mkdir(parents=True)
    outputs = ['transcript.md','transcript/VMj-3S1tku0.json','transcript/VMj-3S1tku0.vtt']
    for name in outputs: (folder/name).write_text('fixture')
    meta = dict(id='VMj-3S1tku0',model='turbo',device='cpu',audio_seconds=60,wall_seconds=6,RTF=.1,GPU_minutes=0,
                outputs={name:w.sha256(folder/name) for name in outputs})
    (td/'VMj-3S1tku0.complete.json').write_text(json.dumps(meta))
    target=tmp_path/'log.tsv'
    w.reconcile_log([folder],target); first=target.read_text()
    w.reconcile_log([folder],target)
    assert target.read_text() == first
    assert len(first.splitlines()) == 2


def test_cuda_internal_entry_refuses_unlocked_launch(monkeypatch):
    monkeypatch.delenv('WHISPER_GPU_LOCKED',raising=False)
    with pytest.raises(RuntimeError,match='internal CUDA worker'):
        w.main(['--worker-folder','unused','--device','cuda'])
