import json
import os
import platform
import time
from collections import Counter
from pathlib import Path
import pytest
from .support import ROOT
from hypothesis import settings

settings.register_profile('ch62', max_examples=24, deadline=None, derandomize=True,
                          database=None)
settings.load_profile('ch62')
START = time.perf_counter()
ROWS = []
COUNTS = {}


def pytest_configure(config):
    # Also register when collected via the repository's default code/ command.
    for marker in ('unit','property','regression','training','data','contract','eval','gpu','spark'):
        config.addinivalue_line('markers', f'{marker}: Chapter 62 suite tier')


def pytest_collection_modifyitems(items):
    global COUNTS
    counts = Counter()
    for item in items:
        if '/suite/' not in str(item.path):
            continue
        counts.update(m.name for m in item.iter_markers() if m.name != 'parametrize')
        if item.get_closest_marker('gpu') and os.environ.get('CH62_GPU') != '1':
            item.add_marker(pytest.mark.skip(reason='CH62_GPU=1 under .gpu.lock required'))
        if item.get_closest_marker('spark') and (os.environ.get('CH62_SPARK') != '1' or platform.node() != 'example-gpu-host'):
            item.add_marker(pytest.mark.skip(reason='CH62_SPARK=1 on example-gpu-host required'))
    COUNTS = dict(counts)


def pytest_runtest_logreport(report):
    if '/suite/' in report.nodeid or report.nodeid.startswith('test_'):
        ROWS.append(dict(nodeid=report.nodeid, phase=report.when, outcome=report.outcome,
                         seconds=report.duration))


def pytest_sessionfinish(session, exitstatus):
    output = os.environ.get('CH62_RECEIPT')
    if output:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(host=platform.node(), machine=platform.machine(),
            seconds=time.perf_counter()-START, exitstatus=int(exitstatus), marker_counts=COUNTS,
            reports=ROWS), indent=2)+'\n')
