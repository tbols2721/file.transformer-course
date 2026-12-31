"""Where the speech-to-text scripts write their files.

Reader default: work/day0/whisper. WHISPER_OUT names another folder for every script
(the author's tracked receipts are in runs/whisper). WHISPER_FIG names the figure folder
of audio_lab.py (the lesson's tracked figures are in tutorial/figures/day0).
Relative values start at the repository root.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = 'work/day0/whisper'


def _resolve(value, root):
    path = Path(value).expanduser()
    return path if path.is_absolute() else Path(root) / path


def out_dir(environ=None, root=ROOT):
    environ = os.environ if environ is None else environ
    return _resolve(environ.get('WHISPER_OUT') or DEFAULT_OUT, root)


def fig_dir(environ=None, root=ROOT):
    environ = os.environ if environ is None else environ
    value = environ.get('WHISPER_FIG')
    return _resolve(value, root) if value else out_dir(environ, root) / 'figures'


def shown(path, root=ROOT):
    """A path as the scripts print it: relative to the repository when it is inside it."""
    try:
        return Path(path).relative_to(root).as_posix()
    except ValueError:
        return str(path)
