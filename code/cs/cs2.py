"""CPU reference algorithms for CS Part 2. Run from the repository root."""
from __future__ import annotations
import argparse
import asyncio
from collections import Counter, OrderedDict
from functools import cache
import hashlib
import heapq
import itertools
import json
import math
from pathlib import Path
import platform
import random
import sys
import threading
import time
import numpy as np


def merge_sort(a):
    if len(a) < 2:
        return list(a)
    m = len(a)//2
    left, right = merge_sort(a[:m]), merge_sort(a[m:])
    out, i, j = [], 0, 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            out.append(left[i]); i += 1
        else:
            out.append(right[j]); j += 1
    return out + left[i:] + right[j:]


def fft_convolve(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if not len(a) or not len(b):
        return np.array([])
    size = len(a)+len(b)-1
    n = 1 << (size-1).bit_length()
    return np.fft.irfft(np.fft.rfft(a, n)*np.fft.rfft(b, n), n)[:size]


def intervals(jobs):
    out, end = [], -math.inf
    for start, stop in sorted(jobs, key=lambda x: (x[1], x[0])):
        if stop <= start:
            raise ValueError('positive duration required')
        if start >= end:
            out.append((start, stop)); end = stop
    return out


def huffman_cost(weights):
    h = list(weights)
    if any(w < 0 for w in h):
        raise ValueError('negative weight')
    heapq.heapify(h)
    total = 0
    while len(h) > 1:
        w = heapq.heappop(h)+heapq.heappop(h)
        total += w; heapq.heappush(h, w)
    return total


def beam_paths(transitions, width, depth):
    if width < 1:
        raise ValueError('positive width required')
    beam = [(1., '')]
    for _ in range(depth):
        beam = sorted(((p*q, s+t) for p,s in beam
                       for t,q in transitions.get(s, [])),
                      key=lambda x: (-x[0], x[1]))[:width]
    return beam


def min_coins(coins, amount):
    if amount < 0 or any(c <= 0 for c in coins):
        raise ValueError('positive denominations and nonnegative amount')
    d = [0]+[math.inf]*amount
    for v in range(1, amount+1):
        d[v] = min((1+d[v-c] for c in coins if c <= v), default=math.inf)
    return d[amount]


def edit_table(a, b):
    d = np.zeros((len(a)+1, len(b)+1), dtype=int)
    d[:,0] = np.arange(len(a)+1); d[0,:] = np.arange(len(b)+1)
    for i,x in enumerate(a, 1):
        for j,y in enumerate(b, 1):
            d[i,j] = min(d[i-1,j]+1, d[i,j-1]+1, d[i-1,j-1]+(x != y))
    return d


def lcs_table(a, b):
    d = np.zeros((len(a)+1, len(b)+1), dtype=int)
    for i,x in enumerate(a, 1):
        for j,y in enumerate(b, 1):
            d[i,j] = d[i-1,j-1]+1 if x == y else max(d[i-1,j], d[i,j-1])
    return d


def knapsack(items, capacity):
    if capacity < 0 or any(w <= 0 for w,v in items):
        raise ValueError('positive integer weights required')
    d = [0]*(capacity+1)
    for w,v in items:
        for c in range(capacity, w-1, -1):
            d[c] = max(d[c], d[c-w]+v)
    return d


def memo_fib(n):
    if n < 0:
        raise ValueError('nonnegative index')
    @cache
    def f(k):
        return k if k < 2 else f(k-1)+f(k-2)
    answer = f(n)
    return answer, f.cache_info().misses


def viterbi_step(previous, transition, emission):
    return np.max(np.asarray(previous)[:,None]*np.asarray(transition), axis=0)*emission


def subsets_sum(a, target):
    if target < 0 or any(x < 0 for x in a):
        raise ValueError('nonnegative problem only')
    out = []
    def visit(i, total, chosen):
        if total > target or total+sum(a[i:]) < target:
            return
        if i == len(a):
            if total == target:
                out.append(chosen)
            return
        visit(i+1, total, chosen)
        visit(i+1, total+a[i], chosen+[a[i]])
    visit(0, 0, [])
    return out


def reservoir(stream, k, seed=0):
    if k < 0:
        raise ValueError('nonnegative capacity')
    rng, out = random.Random(seed), []
    for i,x in enumerate(stream):
        if i < k:
            out.append(x)
        else:
            j = rng.randrange(i+1)
            if j < k:
                out[j] = x
    return out


def minhash_exact(a, b):
    union = sorted(set(a)|set(b))
    if not union or not a or not b:
        raise ValueError('nonempty sets')
    hits = total = 0
    for p in itertools.permutations(union):
        hits += next(x for x in p if x in a) == next(x for x in p if x in b)
        total += 1
    return hits, total


class Bloom:
    """Fixed seed, stable digest hashes; no deletion. Hash independence is a model."""
    def __init__(self, m=64, k=3):
        if m <= 0 or k <= 0:
            raise ValueError('positive dimensions')
        self.m, self.k, self.bits = m, k, 0
    def positions(self, x):
        return [int.from_bytes(hashlib.sha256(f'{i}:{x}'.encode()).digest(), 'big') % self.m
                for i in range(self.k)]
    def add(self, x):
        for p in self.positions(x):
            self.bits |= 1 << p
    def __contains__(self, x):
        return all(self.bits & (1 << p) for p in self.positions(x))


def linear_count(bits):
    m, zeros = len(bits), list(bits).count(0)
    return -m*math.log(zeros/m) if zeros else math.inf


def misra_gries(stream, k):
    if k < 2:
        raise ValueError('k >= 2')
    c = {}
    for x in stream:
        if x in c:
            c[x] += 1
        elif len(c) < k-1:
            c[x] = 1
        else:
            c = {y:n-1 for y,n in c.items() if n > 1}
    return c


def kahan(values):
    s = c = np.float32(0)
    for x in values:
        y = np.float32(x)-c
        t = np.float32(s+y)
        c = np.float32((t-s)-y)
        s = t
    return float(s)


def power(A, x, steps):
    A, x = np.asarray(A, dtype=float), np.asarray(x, dtype=float)
    if np.linalg.norm(x) == 0:
        raise ValueError('zero start')
    x /= np.linalg.norm(x)
    for _ in range(steps):
        y = A@x
        if np.linalg.norm(y) == 0:
            raise ValueError('zero iterate')
        x = y/np.linalg.norm(y)
    return x


def binary_power(a, n, mod=None):
    if n < 0:
        raise ValueError('nonnegative exponent')
    out = 1 if mod is None else 1 % mod
    while n:
        if n & 1:
            out *= a
            if mod is not None: out %= mod
        a *= a
        if mod is not None: a %= mod
        n >>= 1
    return out


def shortest(graph, start, goal, heuristic=None):
    if any(w < 0 for edges in graph.values() for v,w in edges):
        raise ValueError('negative edge')
    h = heuristic or (lambda _: 0)
    dist, heap = {start:0}, [(h(start), 0, start)]
    while heap:
        _,g,u = heapq.heappop(heap)
        if g != dist[u]: continue
        if u == goal: return g
        for v,w in graph.get(u, []):
            ng = g+w
            if ng < dist.get(v, math.inf):
                dist[v] = ng; heapq.heappush(heap, (ng+h(v), ng, v))
    return math.inf


class UnionFind:
    def __init__(self, n):
        self.p, self.size = list(range(n)), [1]*n
    def find(self, x):
        while x != self.p[x]:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x
    def union(self, a, b):
        a,b = self.find(a),self.find(b)
        if a == b: return False
        if self.size[a] < self.size[b]: a,b = b,a
        self.p[b] = a; self.size[a] += self.size[b]
        return True


def pagerank(P, alpha=.8, steps=2):
    P = np.asarray(P, dtype=float)
    if not 0 <= alpha < 1 or not np.allclose(P.sum(axis=0), 1) or np.any(P < 0):
        raise ValueError('column stochastic P and damping in [0,1)')
    v = np.ones(len(P))/len(P)
    for _ in range(steps): v = alpha*(P@v)+(1-alpha)/len(P)
    return v


def prefix_function(pattern):
    pi = [0]*len(pattern)
    for i in range(1, len(pattern)):
        j = pi[i-1]
        while j and pattern[i] != pattern[j]: j = pi[j-1]
        if pattern[i] == pattern[j]: j += 1
        pi[i] = j
    return pi


def kmp(text, pattern):
    if not pattern: return list(range(len(text)+1))
    pi, out, j = prefix_function(pattern), [], 0
    for i,c in enumerate(text):
        while j and c != pattern[j]: j = pi[j-1]
        if c == pattern[j]: j += 1
        if j == len(pattern):
            out.append(i-j+1); j = pi[j-1]
    return out


def rabin_karp(text, pattern, base=257, modulus=1000000007):
    n,m = len(text),len(pattern)
    if not m: return list(range(n+1))
    if m > n: return []
    power_b = pow(base, m-1, modulus)
    hp = ht = 0
    for a,b in zip(text[:m], pattern):
        ht = (base*ht+ord(a))%modulus; hp = (base*hp+ord(b))%modulus
    out = []
    for i in range(n-m+1):
        if ht == hp and text[i:i+m] == pattern: out.append(i)
        if i+m < n:
            ht = ((ht-ord(text[i])*power_b)*base+ord(text[i+m]))%modulus
    return out


def suffix_array(s):
    return sorted(range(len(s)), key=lambda i:s[i:])


def bpe(tokens, rounds):
    tokens, history, scans = list(tokens), [], 0
    for _ in range(rounds):
        scans += max(0, len(tokens)-1)
        counts = Counter(zip(tokens,tokens[1:]))
        if not counts: break
        pair = min(counts, key=lambda p:(-counts[p],p))
        history.append(pair)
        out, i = [], 0
        while i < len(tokens):
            if i+1 < len(tokens) and (tokens[i],tokens[i+1]) == pair:
                out.append(tokens[i]+tokens[i+1]); i += 2
            else: out.append(tokens[i]); i += 1
        tokens = out
    return tokens, history, scans


def quickselect(a, k, seed=0):
    if not 0 <= k < len(a): raise ValueError('rank outside array')
    a, rng = list(a), random.Random(seed)
    while True:
        p = rng.choice(a)
        lo = [x for x in a if x < p]; eq = [x for x in a if x == p]
        if k < len(lo): a = lo
        elif k < len(lo)+len(eq): return p
        else:
            k -= len(lo)+len(eq); a = [x for x in a if x > p]


def top_p(probabilities, p):
    a = np.asarray(probabilities, dtype=float)
    if not 0 < p <= 1 or not len(a) or np.any(a < 0) or not np.isclose(a.sum(), 1):
        raise ValueError('normalized probabilities and p in (0,1]')
    order = np.argsort(-a, kind='stable')
    stop = min(len(a), int(np.searchsorted(np.cumsum(a[order]), p))+1)
    return order[:stop].tolist()


def pack_int4(a):
    if len(a)%2 or any(x < -8 or x > 7 for x in a):
        raise ValueError('even number of signed int4 values')
    return [(a[i]&15)|((a[i+1]&15)<<4) for i in range(0,len(a),2)]


def unpack_int4(packed):
    return [n-16 if n >= 8 else n for b in packed for n in (b&15, (b>>4)&15)]


def race_demo(locked=False):
    box, barrier, lock = [0], threading.Barrier(2), threading.Lock()
    def work():
        if locked:
            with lock: box[0] = box[0]+1
        else:
            old = box[0]
            barrier.wait(timeout=10)
            box[0] = old+1
    threads = [threading.Thread(target=work) for _ in range(2)]
    for t in threads: t.start()
    for t in threads: t.join(timeout=15)
    if any(t.is_alive() for t in threads): raise RuntimeError('worker stuck')
    return box[0]


def loader_values(workers=2, timeout=15):
    """Compare ordered batches, with a finite wait for spawned workers.

    Python batches keep this scheduling example independent of PyTorch's
    tensor-sharing IPC. Real tensor batches need that additional facility.
    ``timeout`` bounds each batch wait, not the whole program or worker startup.
    """
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 0:
        raise ValueError('workers must be a nonnegative integer')
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('timeout must be positive and finite')
    from torch.utils.data import DataLoader
    kwargs = {'multiprocessing_context':'spawn', 'timeout':timeout} if workers else {}
    # range and the built-in list are picklable under spawn; no tensor storage
    # crosses a process boundary. Keep actual workers, order and batching.
    loader = DataLoader(range(6), batch_size=2, num_workers=workers,
                        shuffle=False, collate_fn=list, **kwargs)
    iterator = iter(loader)
    # DataLoader has no public iterator close. Use the shutdown operation its
    # destructor uses: an exception traceback can otherwise retain the iterator
    # and delay worker cleanup for as long as the caller stores that exception.
    try:
        batches = list(iterator)
    except BaseException as error:
        if workers:
            try:
                iterator._shutdown_workers()
            except Exception as cleanup_error:
                error.add_note(f'DataLoader worker shutdown also failed: {cleanup_error!r}')
        raise
    else:
        if workers:
            iterator._shutdown_workers()
        return batches


class LRU:
    def __init__(self, capacity):
        if capacity < 0: raise ValueError('negative capacity')
        self.capacity, self.data = capacity, OrderedDict()
    def get(self, key, default=None):
        if key not in self.data: return default
        self.data.move_to_end(key); return self.data[key]
    def put(self, key, value):
        self.data[key] = value; self.data.move_to_end(key)
        if len(self.data) > self.capacity: self.data.popitem(last=False)


class TokenBucket:
    def __init__(self, capacity, rate, now=0):
        if capacity <= 0 or rate < 0: raise ValueError('invalid bucket')
        self.capacity, self.rate, self.tokens, self.last = capacity, rate, capacity, now
    def allow(self, now, cost=1):
        if now < self.last or cost <= 0: raise ValueError('monotonic time, positive cost')
        self.tokens = min(self.capacity, self.tokens+(now-self.last)*self.rate)
        self.last = now
        if cost > self.tokens: return False
        self.tokens -= cost; return True


def ring_owner(ring, key):
    if not ring: raise ValueError('empty ring')
    for position, name in sorted(ring):
        if position >= key: return name
    return min(ring)[1]


def two_sum(a, target):
    seen = {}
    for j,x in enumerate(a):
        if target-x in seen: return seen[target-x], j
        seen[x] = j
    return None


# Each value is the exact 3--10-line Python block printed in the textbook.
SNIPPETS = {}

def run_item(name):
    exec(SNIPPETS[name], globals().copy())


def benchmark(outdir='runs/cs/cs2', figure='tutorial/figures/cs/cs2_crossover.png'):
    """Time convolution and BPE; save bench.json under outdir and the plot at figure."""
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rows = []
    for n in (16,64,256,1024,4096,8192):
        a,b = rng.normal(size=(2,n))
        reference = np.convolve(a,b)
        actual = fft_convolve(a,b)
        np.testing.assert_allclose(actual, reference, atol=1e-10, rtol=1e-10)
        times = {}
        for label,fn in [('direct',lambda:np.convolve(a,b)),('fft',lambda:fft_convolve(a,b))]:
            fn()
            samples = []
            for _ in range(7):
                start = time.perf_counter_ns()
                fn()
                samples.append((time.perf_counter_ns()-start)/1000)
            times[label+'_us'] = samples
        rows.append({'n':n, **times, 'max_abs_error':float(np.max(np.abs(actual-reference)))})
    bpe_rows = []
    for n in (256,1024,4096):
        tokens = [chr(97+int(x)) for x in rng.integers(0,8,n)]
        for rounds in (4,16):
            samples = []
            for _ in range(5):
                start = time.perf_counter_ns(); result = bpe(tokens, rounds)
                samples.append((time.perf_counter_ns()-start)/1000)
            bpe_rows.append({'n':n,'rounds':rounds,'scans':result[2],'us':samples})
    record = {'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,
              'seed':0,'fft':rows,'bpe':bpe_rows}
    (out/'bench.json').write_text(json.dumps(record, indent=2)+'\n')
    plot_benchmark(record, figure)
    print('n direct_us fft_us max_abs_error')
    for r in rows:
        print(r['n'], f"{np.median(r['direct_us']):.3f}", f"{np.median(r['fft_us']):.3f}", f"{r['max_abs_error']:.3g}")
    print('BPE n rounds pair_visits median_us')
    for r in bpe_rows: print(r['n'],r['rounds'],r['scans'],f"{np.median(r['us']):.3f}")


def plot_benchmark(record, figure='tutorial/figures/cs/cs2_crossover.png'):
    """Render saved observations without repeating or changing timings."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter
    rows, bpe_rows = record['fft'], record['bpe']
    fig,axes = plt.subplots(1,2,figsize=(10,4))
    for label in ('direct','fft'):
        axes[0].loglog([r['n'] for r in rows], [np.median(r[label+'_us']) for r in rows], 'o-',label=label)
    axes[0].set(xlabel='Equal operand length',ylabel='Median microseconds',title='CPU convolution; seven repetitions')
    axes[0].legend()
    for rounds in (4,16):
        rs = [r for r in bpe_rows if r['rounds']==rounds]
        axes[1].loglog([r['n'] for r in rs],[np.median(r['us']) for r in rs],'o-',label=f'{rounds} merges')
    axes[1].set(xlabel='Initial symbols',ylabel='Median microseconds',title='Naive BPE; five repetitions')
    axes[1].xaxis.set_major_locator(FixedLocator([256, 1024, 4096]))
    axes[1].xaxis.set_major_formatter(ScalarFormatter())
    axes[1].xaxis.set_minor_locator(NullLocator())
    axes[1].legend(); fig.tight_layout()
    Path(figure).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure,dpi=150); plt.close(fig)
SNIPPETS.update({
'merge': '''a = [4, 1, 3, 2]
print(merge_sort(a[:2]), merge_sort(a[2:]))
print(merge_sort(a))''',
'fft': '''a, b = np.array([1., 2.]), np.array([3., 4.])
print(np.convolve(a, b).tolist())
print(np.round(fft_convolve(a, b), 8).tolist())''',
'greedy': '''jobs = [(0, 3), (0, 1), (1, 2)]
print(intervals(jobs))
print(min_coins([1, 3, 4], 6))''',
'huffman': '''weights = [5, 2, 1, 1]
print(huffman_cost(weights))
print(huffman_cost(weights)/sum(weights))''',
'beam': '''tree = {'': [('a', .6), ('b', .4)], 'a': [('x', .5), ('y', .5)], 'b': [('x', .9), ('y', .1)]}
print(beam_paths(tree, 1, 2))
print(beam_paths(tree, 2, 2))''',
'dp': '''coins = [1, 3, 4]
print([min_coins(coins, n) for n in range(7)])
print(min_coins([2], 3))''',
'edit': '''a, b = 'cat', 'cut'
d = edit_table(a, b)
print(d.tolist())
print(int(d[-1, -1]), round(int(d[-1, -1])/len(a), 6))''',
'lcs': '''a, b = 'abc', 'ac'
d = lcs_table(a, b)
print(d.tolist())
print(int(d[-1, -1]))''',
'knapsack': '''items = [(2, 3), (3, 4), (4, 5)]
print(knapsack(items, 5))
print(knapsack([(2, 3)], 4))''',
'memo': '''answer, misses = memo_fib(6)
print(answer, misses)
print([memo_fib(n)[0] for n in range(7)])''',
'seqdp': '''p = np.array([.6, .4])
T = np.array([[.7, .3], [.2, .8]])
print(np.round(viterbi_step(p, T, np.array([.5, .25])), 4).tolist())
print(np.round((p @ T)*np.array([.5, .25]), 4).tolist())''',
'backtrack': '''a = [2, 3, 5]
print(subsets_sum(a, 5))
print(subsets_sum([0, 2], 2))''',
'reservoir': '''sample = reservoir(range(8), 3, seed=0)
print(sample)
print(reservoir(range(2), 3, seed=0))''',
'jl': '''x = np.array([1., 1.])
R = np.array([[1., 1.]])/np.sqrt(2)
print(float(x @ x), float(np.sum((R @ x)**2)))
print(float(np.sum((R @ np.array([1., -1.]))**2)))''',
'minhash': '''hits, total = minhash_exact({1, 2}, {2, 3})
print(hits, total, round(hits/total, 6))
print(round(1-(1-(1/3)**2)**3, 6))''',
'bloom': '''f = Bloom(8, 2)
f.add('a'); f.add('b')
print(f.positions('a'), f.positions('b'))
print('a' in f, 'b' in f, 'c' in f, f.bits.bit_count())''',
'distinct': '''bits = [1, 0, 1, 0, 0, 0, 0, 0]
print(round(linear_count(bits), 6))
print(linear_count([0]*8), linear_count([1]*8))''',
'heavy': '''stream = list('abacada')
candidates = misra_gries(stream, 3)
print(candidates)
print({x:stream.count(x) for x in candidates})''',
'kahan': '''values = np.array([1e8, 1., 1., 1., 1., 1., 1., 1., 1.], dtype=np.float32)
s = np.float32(0)
for x in values: s = np.float32(s+x)
print(float(s), kahan(values), math.fsum(map(float, values)))''',
'power': '''A = np.diag([2., 1.])
x = power(A, [1., 1.], 2)
print(np.round(x, 6).tolist())
print(round(float(x @ A @ x), 6), round(float(np.linalg.norm(A@x-(x@A@x)*x)), 6))''',
'binexp': '''print(binary_power(3, 5))
print(binary_power(3, 5, 7))
print(binary_power(3, 0))''',
'dijkstra': '''g = {'s':[('a', 2), ('t', 5)], 'a':[('t', 1)], 't':[]}
print(shortest(g, 's', 't'))
print(shortest(g, 's', 't', {'s':3, 'a':1, 't':0}.__getitem__))''',
'union': '''u = UnionFind(4)
print(u.union(0, 1), u.union(2, 3), u.union(1, 2), u.union(0, 3))
print([u.find(i) for i in range(4)])''',
'pagerank': '''P = np.array([[0., .5], [1., .5]])
print(np.round(pagerank(P, steps=1), 4).tolist())
print(np.round(pagerank(P, steps=2), 4).tolist())''',
'strings': '''print(prefix_function('abab'))
print(kmp('ababab', 'abab'))
print(rabin_karp('ababab', 'abab', modulus=2))''',
'suffix': '''s = 'banana'
sa = suffix_array(s)
print(sa)
print([s[i:] for i in sa])''',
'bpe': '''tokens, merges, scans = bpe(list('abab'), 2)
print(tokens, merges, scans)
print(bpe(list('aaa'), 1))''',
'select': '''print(quickselect([4, 1, 3, 2], 2))
print(top_p([.5, .3, .2], .7))
print(top_p([.5, .3, .2], .5))''',
'bits': '''packed = pack_int4([-1, 7, -8, 0])
print(packed, unpack_int4(packed))
print((0b1010 & 0b1100), (0b1010 | 0b1100), (0b1010).bit_count())''',
'concurrency': '''print(race_demo(False), race_demo(True))
print(loader_values(workers=0))
print(loader_values(workers=2))''',
'lru': '''c = LRU(2)
c.put('a', 1); c.put('b', 2)
print(c.get('a'))
c.put('c', 3)
print(list(c.data), c.get('b'))''',
'limiter': '''b = TokenBucket(2, 1)
print([b.allow(t) for t in [0, 0, 0, .5, 1]])
print(b.tokens)''',
'hashing': '''ring = [(2, 'A'), (7, 'B')]
print([ring_owner(ring, k) for k in [1, 4, 8]])
print([ring_owner(ring+[(5, 'C')], k) for k in [1, 4, 8]])''',
'interview': '''print(two_sum([3, 3], 6))
print(two_sum([1, 2, 4], 8))
print(two_sum([], 0))''',
'drills': '''cases = [([3, 3], 6), ([1, 2, 4], 8)]
print([two_sum(a, t) for a, t in cases])
print(len(list(itertools.combinations(range(4), 2))))''',
'schedule': '''sessions = np.array([6, 6, 6, 6, 8, 8])
print(sessions.cumsum().tolist())
print(int(sessions.sum()))''',
})

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--item', choices=['all', *SNIPPETS], default='all')
    parser.add_argument('--benchmark', action='store_true')
    parser.add_argument('--out', default=None,
                        help="(benchmark) write bench.json and cs2_crossover.png here instead of the author's "
                             "runs/cs/cs2 and tutorial/figures/cs")
    args = parser.parse_args()
    if args.benchmark:
        if args.out is None:
            benchmark()
        else:
            benchmark(args.out, Path(args.out) / 'cs2_crossover.png')
    else:
        for name in (SNIPPETS if args.item == 'all' else [args.item]):
            print(f'[{name}]'); run_item(name)
