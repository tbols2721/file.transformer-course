"""Execute the chapter's deterministic address and storage assertions."""
import importlib.util
from pathlib import Path


def test_labeled_head_layout(capsys):
    path = Path(__file__).with_name('04_head_layout.py')
    spec = importlib.util.spec_from_file_location('head_layout', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main()
    output = capsys.readouterr().out
    assert 'prediction values: 14 18' in output
    assert 'wrong-layout rejection: passed' in output
    assert 'compatible noncontiguous view, copies, merge: passed' in output
