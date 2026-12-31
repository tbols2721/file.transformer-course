"""Explicit reduced-CI asset policy, loaded only by the example workflow.

Skip complete asset-contract modules, not arbitrary FileNotFoundError failures.
The full laptop suite remains the acceptance gate for these local libraries.
"""
import os
from pathlib import Path
import pytest

ASSET_MODULES = {
 'code/day0/test_courses_a.py', 'code/day0/test_courses_b.py',
 'code/day0/test_courses_c.py', 'code/day0/test_missing_semester.py',
 'code/day0/test_cs61a.py', 'code/day0/test_pattis.py',
 'code/day0/test_karpathy.py', 'code/day0/test_karpathy_repos.py',
 'code/reading/test_courses.py', 'code/reading/test_cited.py',
 'code/reading/test_explainers_09.py',
}

def pytest_configure(config):
    config.addinivalue_line('markers', 'local_assets: requires ignored course or shelf assets')

def pytest_collection_modifyitems(config, items):
    if os.environ.get('DAY0_CI_NO_ASSETS') != '1': return
    root=Path(config.rootpath)
    count=0
    for item in items:
        rel=Path(item.path).relative_to(root).as_posix()
        if rel in ASSET_MODULES:
            item.add_marker(pytest.mark.local_assets)
            item.add_marker(pytest.mark.skip(reason='Reduced CI: ignored course/shelf assets; run full local asset suite separately'))
            count+=1
    config._day0_asset_skips=count

def pytest_terminal_summary(terminalreporter):
    n=getattr(terminalreporter.config,'_day0_asset_skips',0)
    if n: terminalreporter.write_line(f'Day 0 CI policy: {n} course/shelf asset checks explicitly skipped; not full-suite equivalence.')
