"""The ignored-vs-missing classifier must fail real gaps and skip only refillable ones."""
import pytest

from course_assets import ROOT, check_targets, split_absent


def test_ignored_file_is_refillable_and_tracked_path_is_missing():
    pdf = ROOT / 'paper/no_such_paper_for_test.pdf'          # matches paper/**/*.pdf
    source = ROOT / 'code/day0/no_such_module_for_test.py'    # git would track this
    truly, restorable = split_absent([pdf, source])
    assert restorable == [pdf] and truly == [source]


def test_ignored_directory_rule_and_manifest_parent():
    folder = ROOT / 'courses/berkeley_cs61a/assets'           # ignored by an "assets/" rule
    parent = ROOT / 'courses/no_such_course/notes/lecture_01'
    child = parent / 'slides.pdf'
    if folder.exists():
        pytest.skip('assets restored on this checkout')
    truly, restorable = split_absent([folder, parent, ROOT / 'courses/no_such_course/x'], refillable=[child])
    assert set(restorable) == {folder, parent}
    assert truly == [ROOT / 'courses/no_such_course/x']


def test_check_targets_fails_on_missing_and_skips_on_refillable():
    with pytest.raises(AssertionError, match='not gitignored'):
        check_targets([('a -> b', ROOT / 'code/day0/no_such_module_for_test.py')], 'refill')
    with pytest.raises(pytest.skip.Exception, match='restore them with: refill'):
        check_targets([('a -> b', ROOT / 'paper/no_such_paper_for_test.pdf')], 'refill')
    check_targets([('a -> b', ROOT / 'README.md')], 'refill')   # present: no skip, no failure
