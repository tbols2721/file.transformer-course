import copy
import itertools
import json
from pathlib import Path
import random
import pytest
import cs1_solutions as s

CATALOG = json.loads(Path(__file__).with_name('cs1_catalog.json').read_text())
CASES = [(r['id'], case) for r in CATALOG for case in r['cases']]

@pytest.mark.parametrize('ident,case', CASES)
def test_catalog(ident, case):
    actual = getattr(s, 'd'+ident)(*copy.deepcopy(case['args']))
    assert actual == case['expected']


def test_all_drills_present():
    assert len(CATALOG) == 40
    assert {r['id'] for r in CATALOG} == {f'{i:02}' for i in range(1,41)}


def test_windows_exhaustively():
    for n in range(1,6):
        for a in itertools.product([-1,0,2], repeat=n):
            a = list(a)
            for k in range(1,n+1):
                assert s.d39(a,k) == [max(a[i:i+k]) for i in range(n-k+1)]
                assert s.d38(a,k) == [sum(a[i:i+k]) for i in range(n-k+1)]


def test_unique_against_enumeration():
    for n in range(6):
        for chars in itertools.product('ab',repeat=n):
            text = ''.join(chars)
            expected = max((j-i for i in range(n+1) for j in range(i,n+1)
                            if len(set(text[i:j])) == j-i),default=0)
            assert s.d18(text) == expected


def test_sorted_algorithms():
    rng = random.Random(0)
    for n in range(50):
        a = [rng.randrange(20) for _ in range(n)]
        expected = sorted(a)
        assert s.d32(a) == s.d33(a,20) == s.d34(a) == expected
        for x in range(21):
            assert s.d37(expected,x) == expected.count(x)


def test_lru_against_list_model():
    rng = random.Random(1)
    for capacity in range(1,5):
        entries, ops, expected = [], [], []
        for _ in range(100):
            key = rng.randrange(6)
            if rng.randrange(2):
                value = rng.randrange(100)
                ops.append(['put',key,value])
                entries = [p for p in entries if p[0] != key] + [(key,value)]
                entries = entries[-capacity:]
            else:
                ops.append(['get',key])
                match = next((p for p in entries if p[0] == key),None)
                expected.append(None if match is None else match[1])
                if match is not None:
                    entries.remove(match); entries.append(match)
        assert s.d40(capacity,ops) == expected
