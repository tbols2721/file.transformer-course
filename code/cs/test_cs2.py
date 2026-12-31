"""Every textbook snippet plus independent small-instance correctness checks."""
import contextlib
import io
import itertools
import math
import multiprocessing
from pathlib import Path
import random
import re
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import cs2
import numpy as np
import pytest

@pytest.mark.parametrize('name',list(cs2.SNIPPETS))
def test_item_transcript(name):
    transcript=(Path(__file__).resolve().parents[2]/'runs/cs/cs2/items.txt').read_text()
    sections=re.split(r'^\[([a-z]+)\]\n',transcript,flags=re.M)
    expected=dict(zip(sections[1::2],sections[2::2]))
    stream=io.StringIO()
    with contextlib.redirect_stdout(stream): cs2.run_item(name)
    assert stream.getvalue()==expected[name]

@pytest.mark.parametrize('n',range(9))
def test_sort_selection(n):
    rng=random.Random(n)
    for _ in range(12):
        a=[rng.randrange(-3,4) for _ in range(n)]
        assert cs2.merge_sort(a)==sorted(a)
        for k in range(n): assert cs2.quickselect(a,k,n)==sorted(a)[k]

@pytest.mark.parametrize('m,n',[(1,1),(2,5),(7,3),(16,17),(65,33)])
def test_fft(m,n):
    rng=np.random.default_rng(m+n); a=rng.normal(size=m); b=rng.normal(size=n)
    np.testing.assert_allclose(cs2.fft_convolve(a,b),np.convolve(a,b),atol=1e-12,rtol=1e-12)
    assert cs2.fft_convolve([],b).size==0

@pytest.mark.parametrize('text', ['', 'aaaaa','ababab','banana','abcde'])
@pytest.mark.parametrize('pattern',['','a','aa','aba','na','xyz'])
def test_strings(text,pattern):
    oracle=[i for i in range(len(text)+1) if text.startswith(pattern,i)]
    assert cs2.kmp(text,pattern)==oracle
    assert cs2.rabin_karp(text,pattern,modulus=2)==oracle


def test_dp_exhaustive():
    # Enumerate actual subsequences independently of the LCS recurrence.
    strings=[''.join(x) for n in range(4) for x in itertools.product('ab',repeat=n)]
    def subs(s): return {''.join(s[i] for i in range(len(s)) if mask>>i&1) for mask in range(1<<len(s))}
    for a in strings:
        for b in strings:
            assert cs2.lcs_table(a,b)[-1,-1]==max(map(len,subs(a)&subs(b)))
            assert cs2.edit_table(a,b)[-1,-1]==cs2.edit_table(b,a)[-1,-1]
    items=[(1,2),(2,5),(3,4),(2,-1)]
    for C in range(8):
        oracle=max(sum(items[i][1] for i in range(4) if m>>i&1) for m in range(16)
                   if sum(items[i][0] for i in range(4) if m>>i&1)<=C)
        assert cs2.knapsack(items,C)[-1]==oracle


def test_graphs_against_floyd_warshall():
    rng=random.Random(0)
    for n in range(2,8):
        d=np.full((n,n),np.inf); np.fill_diagonal(d,0)
        g={i:[] for i in range(n)}
        for i in range(n):
            for j in range(n):
                if i!=j and rng.random()<.35:
                    w=rng.randrange(6); g[i].append((j,w)); d[i,j]=w
        for k in range(n): d=np.minimum(d,d[:,k,None]+d[None,k,:])
        for i in range(n):
            for j in range(n): assert cs2.shortest(g,i,j)==d[i,j]


def test_filters_sampling_and_packing():
    bloom=cs2.Bloom()
    for i in range(100): bloom.add(i)
    assert all(i in bloom for i in range(100))
    for a in range(-8,8):
        for b in range(-8,8): assert cs2.unpack_int4(cs2.pack_int4([a,b]))==[a,b]
    # Verify inclusion probabilities by exact enumeration of all replacement draws.
    counts=[0]*4
    for j2,j3 in itertools.product(range(3),range(4)):
        out=[0,1]
        if j2<2: out[j2]=2
        if j3<2: out[j3]=3
        for x in out: counts[x]+=1
    assert counts==[6]*4
    assert cs2.reservoir(range(20),0)==[]


def test_greedy_against_subsets():
    jobs=[(0,2),(1,3),(2,4),(3,4),(4,6)]
    best=0
    for mask in range(1<<len(jobs)):
        subset=sorted(jobs[i] for i in range(len(jobs)) if mask>>i&1)
        if all(a[1]<=b[0] for a,b in zip(subset,subset[1:])): best=max(best,len(subset))
    assert len(cs2.intervals(jobs))==best


def test_numerics_and_systems():
    for n in range(20): assert cs2.binary_power(7,n,11)==pow(7,n,11)
    P=np.array([[0,.5],[1,.5]])
    p=cs2.pagerank(P,steps=100)
    np.testing.assert_allclose(p,.8*P@p+.1,atol=1e-12)
    for locked,expected in [(False,1),(True,2)]:
        for _ in range(10): assert cs2.race_demo(locked)==expected
    c=cs2.LRU(0); c.put('a',1); assert not c.data
    b=cs2.TokenBucket(2,1); assert b.allow(0,2); assert not b.allow(0)
    assert b.allow(100,2)
    with pytest.raises(ValueError): b.allow(99)
    with pytest.raises(ValueError): cs2.shortest({'a':[('b',-1)]},'a','b')


def test_heavy_hitters_exhaustive():
    for a in itertools.product('abc',repeat=6):
        candidates=cs2.misra_gries(a,3)
        assert all(x in candidates for x in set(a) if a.count(x)>len(a)/3)
        assert all(c<=a.count(x) for x,c in candidates.items())


def test_hand_arithmetic():
    # Intermediate calculations printed in the chapter, not just terminal answers.
    A=np.fft.fft([1,2,0,0]); B=np.fft.fft([3,4,0,0])
    np.testing.assert_allclose(A,[3,1-2j,-1,1+2j],atol=1e-14)
    np.testing.assert_allclose(B,[7,3-4j,-1,3+4j],atol=1e-14)
    np.testing.assert_allclose(A*B,[21,-5-10j,1,-5+10j],atol=1e-14)
    np.testing.assert_allclose(np.fft.ifft(A*B),[3,10,8,0],atol=1e-14)
    np.testing.assert_allclose(np.fft.ifft(np.fft.fft([1,2])*np.fft.fft([3,4])),[11,10],atol=1e-14)
    assert cs2.knapsack([(2,3)],5)==[0,0,3,3,3,3]
    assert cs2.knapsack([(2,3),(3,4)],5)==[0,0,3,4,4,7]
    x=np.array([4,1])/np.sqrt(17); A=np.diag([2,1])
    assert np.isclose(x@A@x,33/17)
    np.testing.assert_allclose(A@x-(x@A@x)*x,np.array([4,-16])/(17*np.sqrt(17)))
    assert np.isclose(np.linalg.norm(A@x-(x@A@x)*x),4/17)
    assert np.spacing(np.float32(1e8))==8
    s=np.float32(1e8); c=np.float32(0)
    corrections=[]
    for _ in range(2):
        y=np.float32(1)-c; t=np.float32(s+y); c=np.float32((t-s)-y); s=t
        corrections.append(float(c))
    assert corrections==[-1,-2]
    assert sum([5,2,1,1])==9 and sum(w*l for w,l in zip([5,2,1,1],[1,2,3,3]))==15
    assert [1+2,1+4,2+4]==[3,5,6]
    assert (15 | (7<<4))==127 and (15 & 8)==8
    assert cs2.minhash_exact({1,2},{2,3})==(2,6)
    assert 4*3//2==6


def test_bpe_preserves_text():
    for n in range(7):
        for chars in itertools.product('ab',repeat=n):
            tokens,history,scans=cs2.bpe(list(chars),5)
            assert ''.join(tokens)==''.join(chars)
            assert scans<=5*max(n-1,0)


def test_interval_contract():
    with pytest.raises(ValueError): cs2.intervals([(1,1)])
    with pytest.raises(ValueError): cs2.intervals([(2,1)])


def _slow_loader_worker(worker_id):
    # A top-level function is picklable under spawn. This forces a real missing
    # batch, rather than mocking DataLoader's timeout or changing its output.
    time.sleep(2)


def _failing_loader_worker(worker_id):
    raise RuntimeError('deliberate loader worker failure')


def test_loader_batches_match_and_workers_exit():
    before = {child.pid for child in multiprocessing.active_children()}
    expected = [[0, 1], [2, 3], [4, 5]]
    assert cs2.loader_values(workers=0) == expected
    assert cs2.loader_values(workers=2) == expected
    assert {child.pid for child in multiprocessing.active_children()} <= before


def test_loader_times_out_when_a_worker_cannot_supply_a_batch(monkeypatch):
    from functools import partial
    import torch.utils.data
    before = {child.pid for child in multiprocessing.active_children()}
    monkeypatch.setattr(torch.utils.data, 'DataLoader',
                        partial(torch.utils.data.DataLoader, worker_init_fn=_slow_loader_worker))
    with pytest.raises(RuntimeError, match='DataLoader timed out') as exc_info:
        cs2.loader_values(workers=2, timeout=0.1)
    # Keep the exception and its iterator-owning traceback alive during the
    # assertion. Discarding them first would merely test destructor cleanup.
    assert exc_info.value.__traceback__ is not None
    assert {child.pid for child in multiprocessing.active_children()} <= before


def test_loader_preserves_worker_failure_and_cleans_up_with_traceback_retained(monkeypatch):
    from functools import partial
    import torch.utils.data
    before = {child.pid for child in multiprocessing.active_children()}
    monkeypatch.setattr(torch.utils.data, 'DataLoader',
                        partial(torch.utils.data.DataLoader, worker_init_fn=_failing_loader_worker))
    with pytest.raises(RuntimeError, match='deliberate loader worker failure') as exc_info:
        cs2.loader_values(workers=2)
    assert exc_info.value.__traceback__ is not None
    assert {child.pid for child in multiprocessing.active_children()} <= before


def test_loader_reports_cleanup_failure_without_replacing_original_error(monkeypatch):
    import torch.utils.data
    original_error = RuntimeError('original batch failure')

    class BrokenIterator:
        shutdown_called = False

        def __iter__(self):
            return self

        def __next__(self):
            raise original_error

        def _shutdown_workers(self):
            self.shutdown_called = True
            raise OSError('secondary cleanup failure')

    iterator = BrokenIterator()
    monkeypatch.setattr(torch.utils.data, 'DataLoader', lambda *args, **kwargs: iterator)
    with pytest.raises(RuntimeError, match='original batch failure') as exc_info:
        cs2.loader_values(workers=2)
    assert exc_info.value is original_error
    assert iterator.shutdown_called
    assert any('secondary cleanup failure' in note for note in original_error.__notes__)


@pytest.mark.parametrize('workers', [-1, 1.5, True])
def test_loader_rejects_invalid_worker_counts(workers):
    with pytest.raises(ValueError, match='nonnegative integer'):
        cs2.loader_values(workers=workers)


@pytest.mark.parametrize('timeout', [0, -1, math.inf, math.nan, True])
def test_loader_rejects_unbounded_batch_waits(timeout):
    with pytest.raises(ValueError, match='positive and finite'):
        cs2.loader_values(timeout=timeout)


def printed_python_blocks(text):
    return re.findall(r'```python\n(.*?)\n```',text,flags=re.S)

def test_printed_code_blocks_are_the_snippets_that_run():
    """CS Part 2 prints each item's code; cs2.SNIPPETS is what --item executes. Keep them identical."""
    lesson=(Path(__file__).resolve().parents[2]/'tutorial/00_cs_foundations_2_algorithms.md').read_text()
    blocks=printed_python_blocks(lesson)
    assert blocks==list(cs2.SNIPPETS.values())
    # The comparison can fail: one changed character in a printed block breaks it.
    changed=lesson.replace(cs2.SNIPPETS['merge'],cs2.SNIPPETS['merge'].replace('[4, 1, 3, 2]','[4, 1, 3, 5]'),1)
    assert printed_python_blocks(changed)!=list(cs2.SNIPPETS.values())
