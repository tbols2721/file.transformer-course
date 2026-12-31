"""require_ignored_files skips only for absent gitignored files."""
import pytest

from runs_artefacts import require_ignored_files


def test_absent_ignored_checkpoint_skips_with_reason():
    with pytest.raises(pytest.skip.Exception, match='make it yourself'):
        require_ignored_files('runs/no_such_run_for_test/last.pt', how='make it yourself')


def test_absent_tracked_file_fails_and_present_file_passes():
    with pytest.raises(AssertionError, match='should track'):
        require_ignored_files('runs/no_such_run_for_test/done.json', how='x')
    require_ignored_files('README.md', how='x')
