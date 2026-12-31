"""CPU companions for CS foundations 1. Run --item all or --bench."""
from __future__ import annotations
import argparse
from collections import deque
import contextlib
import heapq
import io
import json
import math
from pathlib import Path
import platform
import statistics
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def merge_sort(a):
    if len(a) < 2:
        return list(a)
    mid = len(a) // 2
    left, right = merge_sort(a[:mid]), merge_sort(a[mid:])
    out, i, j = [], 0, 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            out.append(left[i]); i += 1
        else:
            out.append(right[j]); j += 1
    return out + left[i:] + right[j:]


def doubling(n):
    capacity = 0
    copies = 0
    trace = []
    for size in range(n):
        if size == capacity:
            copies += size
            capacity = max(1, 2 * capacity)
        trace.append((size + 1, capacity, copies))
    return trace


def kmp(text, pattern):
    """First match index; empty pattern matches at zero."""
    if not pattern:
        return 0
    pi = [0] * len(pattern)
    j = 0
    for i in range(1, len(pattern)):
        while j and pattern[i] != pattern[j]:
            j = pi[j - 1]
        if pattern[i] == pattern[j]:
            j += 1
        pi[i] = j
    j = 0
    for i, char in enumerate(text):
        while j and char != pattern[j]:
            j = pi[j - 1]
        if char == pattern[j]:
            j += 1
        if j == len(pattern):
            return i - j + 1
    return -1


def bfs(g, start):
    distance = {start: 0}
    q = deque([start])
    while q:
        u = q.popleft()
        for v in g[u]:
            if v not in distance:
                distance[v] = distance[u] + 1
                q.append(v)
    return distance


def dfs(g, start):
    seen, out, stack = set(), [], [start]
    while stack:
        u = stack.pop()
        if u in seen:
            continue
        seen.add(u); out.append(u)
        stack.extend(reversed(g[u]))
    return out


def topo(g):
    degree = {u: 0 for u in g}
    for neighbors in g.values():
        for v in neighbors:
            degree[v] += 1
    q = deque(u for u in g if degree[u] == 0)
    out = []
    while q:
        u = q.popleft(); out.append(u)
        for v in g[u]:
            degree[v] -= 1
            if degree[v] == 0:
                q.append(v)
    if len(out) != len(g):
        raise ValueError('directed cycle')
    return out


def dijkstra(g, start):
    if any(w < 0 for edges in g.values() for _, w in edges):
        raise ValueError('nonnegative weights required')
    dist = {u: math.inf for u in g}
    dist[start] = 0
    queue = [(0, start)]
    while queue:
        d, u = heapq.heappop(queue)
        if d != dist[u]:
            continue
        for v, w in g[u]:
            if d + w < dist[v]:
                dist[v] = d + w
                heapq.heappush(queue, (d + w, v))
    return dist


def components(g):
    seen, result = set(), []
    for u in g:
        if u not in seen:
            part = dfs(g, u)
            seen.update(part); result.append(sorted(part))
    return result


def trie(words):
    root = {}
    for word in words:
        node = root
        for char in word:
            node = node.setdefault(char, {})
        node[None] = True
    return root


def longest_prefix(root, text):
    node, best = root, (0 if None in root else -1)
    for i, char in enumerate(text):
        if char not in node:
            break
        node = node[char]
        if None in node:
            best = i + 1
    return None if best < 0 else text[:best]


def counting_sort(a, k):
    counts = [0] * k
    for x in a:
        if not 0 <= x < k:
            raise ValueError('outside key range')
        counts[x] += 1
    return [x for x, c in enumerate(counts) for _ in range(c)]


def radix(a):
    if any(x < 0 for x in a):
        raise ValueError('nonnegative integers required')
    out = list(a)
    place = 1
    while out and max(out) // place:
        buckets = [[] for _ in range(10)]
        for x in out:
            buckets[(x // place) % 10].append(x)
        out = [x for bucket in buckets for x in bucket]
        place *= 10
    return out


def lower_bound(a, target):
    lo, hi = 0, len(a)
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo


def pair_sum(a, target):
    lo, hi = 0, len(a) - 1
    while lo < hi:
        total = a[lo] + a[hi]
        if total == target:
            return lo, hi
        if total < target:
            lo += 1
        else:
            hi -= 1
    return None


def windows(a, k):
    if not 1 <= k <= len(a):
        raise ValueError('window outside sequence')
    value = sum(a[:k]); out = [value]
    for i in range(k, len(a)):
        value += a[i] - a[i-k]; out.append(value)
    return out


# These are the exact three-to-ten-line snippets printed in the chapter.
SNIPPETS = {
'algorithm': '''a = [3, 1, 4]
total = 0
for x in a:
    total += x
print(total, len(a))''',
'ram': '''a = [3, 1, 4]
adds = 0
for x in a:
    adds += 1
print(adds, sum(a), 8 * len(a))''',
'invariant': '''a = [3, -1, 4]
prefix = [0]
for x in a:
    prefix.append(prefix[-1] + x)
print(prefix)''',
'asymptotic': '''n = np.arange(1, 6)  # (5,)
t = 5*n + 9  # (5,)
print(t.tolist())
print(bool(np.all(5*n <= t) and np.all(t <= 14*n)))''',
'growth': '''n = np.array([10**k for k in range(3, 8)], dtype=np.int64)  # (5,)
for v in n:
    print(int(v), round(math.log2(int(v)), 2), int(v*v))''',
'recurrence': '''levels = [8, 8, 8]
print(sum(levels), len(levels))
print(merge_sort([4, 1, 3, 2]))''',
'array': '''x = np.array([3, 1, 4], dtype=np.int32)  # (3,)
print(x[2].item(), x.itemsize, x.nbytes)
print([i*x.itemsize for i in range(len(x))])''',
'dynamic': '''trace = doubling(8)
print(trace)
print(8 + trace[-1][2])''',
'linked': '''nodes = {"A": [3, "B"], "B": [4, None]}
nodes["X"] = [1, nodes["A"][1]]
nodes["A"][1] = "X"
print(nodes)''',
'stack': '''s = []
s.extend([3, 1, 4])
print(s.pop(), s.pop(), s.pop())''',
'queue': '''q = deque([3, 1, 4])
print(q.popleft())
q.append(2)
print(list(q))''',
'hash': '''keys = [1, 5, 9]
buckets = [[] for _ in range(4)]
for x in keys:
    buckets[x % 4].append(x)
print(buckets, len(keys)/len(buckets))''',
'dict': '''d = dict(a=1, b=2)
d["a"] = 3
del d["b"]
d["b"] = 4
print(list(d.items()), sorted(set([2, 1, 2])))''',
'string': '''parts = ["at", "ten", "tion"]
print("".join(parts))
print([len("".join(parts[:i])) for i in range(1, 4)])''',
'search': '''text, pattern = "ababac", "abac"
print(kmp(text, pattern))
print(text[2:6], text.find(pattern))''',
'bst': '''tree = (3, (1, None, (2, None, None)), (4, None, None))
node, path = tree, []
while node:
    key, left, right = node; path.append(key)
    if key == 2: break
    node = left if 2 < key else right
print(path)''',
'balanced': '''height_nodes = [1, 2]
for _ in range(4):
    height_nodes.append(1 + height_nodes[-1] + height_nodes[-2])
print(height_nodes)''',
'traversal': '''tree = (2, (1, None, None), (3, None, None))
def inorder(t):
    if t:
        yield from inorder(t[1]); yield t[0]; yield from inorder(t[2])
print(list(inorder(tree)))''',
'heap': '''h = [4, 1, 3, 2]
heapq.heapify(h)
print(h)
print([heapq.heappop(h) for _ in range(4)])''',
'graph': '''g = {0: [1], 1: [0, 2], 2: [1], 3: []}
print([len(g[u]) for u in g])
print(sum(map(len, g.values()))//2, len(g)**2)''',
'bfs': '''g = {0: [1, 2], 1: [3], 2: [3], 3: []}
print(bfs(g, 0))
print(dfs(g, 0))''',
'dfs': '''g = {0: [1, 2], 1: [3], 2: [3], 3: []}
print(dfs(g, 0))
print(len(set(dfs(g, 0))))''',
 'topo': '''g = {"x": ["a", "b"], "a": ["loss"], "b": ["loss"], "loss": []}
order = topo(g)
print(order, list(reversed(order)))''',
'dijkstra': '''g = {0: [(1, 4), (2, 1)], 1: [], 2: [(1, 2)], 3: []}
d = dijkstra(g, 0)
print(d)''',
'components': '''g = {0: [1], 1: [0], 2: [3], 3: [2], 4: []}
print(components(g))
print(len(components(g)))''',
'trie': '''root = trie(["a", "at", "as"])
print(longest_prefix(root, "atom"))
print(longest_prefix(root, "to"))''',
'sorting': '''a = [4, 1, 3, 2]
print(merge_sort(a))
print(math.factorial(len(a)), math.ceil(math.log2(math.factorial(len(a)))))''',
'radix': '''a = [21, 13, 12, 21]
print(counting_sort([2, 1, 2, 0], 3))
print(radix(a))''',
'stability': '''records = [(2, "a"), (1, "b"), (2, "c")]
print(sorted(records, key=lambda r: r[0]))
x = np.array([2, 1, 2])  # (3,)
print(np.argsort(x, kind="stable").tolist())''',
'binary': '''a = [2, 4, 4, 7]
print(lower_bound(a, 4), lower_bound(a, 8))
print([lower_bound([8, 16, 32], x) for x in [7, 8, 9, 33]])''',
'window': '''a = [1, 2, 4, 7]
print(pair_sum(a, 6))
print(windows(a, 2))''',
'layout': '''import torch
x = torch.arange(6).reshape(2, 3)  # (2,3)
y = x.T  # (3,2)
z = y.contiguous()  # (3,2)
print(x.stride(), y.stride(), z.stride())
print(x.data_ptr() == y.data_ptr(), y.data_ptr() == z.data_ptr())''',
'performance': '''values = (x*x for x in range(4))
print(next(values), list(values), list(values))
print(sys.getrecursionlimit())''',
}


def run_item(name):
    namespace = dict(globals())
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        exec(SNIPPETS[name], namespace)
    return buffer.getvalue().rstrip()


def timed(fn, repeats=3, loops=1):
    fn()  # warm the same workload
    samples = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        for _ in range(loops):
            fn()
        samples.append((time.perf_counter_ns() - start)/loops/1e6)
    return {'median_ms': statistics.median(samples), 'samples_ms': samples}


def benchmarks():
    rng = np.random.default_rng(0)
    result = {'environment': {'python': sys.version, 'platform': platform.platform(),
              'numpy': np.__version__, 'timer': 'perf_counter_ns', 'repeats': 3},
              'growth': [], 'lookup': [], 'append': [], 'topk': []}
    for n in [10**k for k in range(3, 8)]:
        a = list(range(n))
        result['growth'].append({'n': n, 'scan': timed(lambda: sum(a)),
            'binary': timed(lambda: lower_bound(a, n), loops=1000),
            'sort_reversed': timed(lambda: sorted(reversed(a)))})
        if n <= 10**6:
            d = dict.fromkeys(a)
            result['lookup'].append({'n': n,
                'list_miss': timed(lambda: -1 in a, loops=10),
                'dict_miss': timed(lambda: -1 in d, loops=10000),
                'dict_build': timed(lambda: dict.fromkeys(a))})
            del d
        del a
    for n in [1000, 10000, 100000]:
        def append_all():
            a = []
            for i in range(n):
                a.append(i)
            return a
        result['append'].append({'n': n, 'append': timed(append_all),
                                  'toy_copies': doubling(n)[-1][2]})
    a = rng.random(100000).tolist()
    for k in [10, 1000, 50000]:
        assert heapq.nlargest(k, a) == sorted(a, reverse=True)[:k]
        result['topk'].append({'n': len(a), 'k': k,
            'heap': timed(lambda: heapq.nlargest(k, a)),
            'sort': timed(lambda: sorted(a, reverse=True)[:k])})
    x = np.ones((2048, 2048), dtype=np.float64)  # (2048,2048)
    result['layout'] = {'shape': list(x.shape), 'nbytes': x.nbytes,
        'row_blocks': timed(lambda: sum(row.sum() for row in x)),
        'column_blocks': timed(lambda: sum(row.sum() for row in x.T)),
        'copy_transpose': timed(lambda: x.T.copy(order='C')),
        'transpose_view': timed(lambda: x.T, loops=10000)}
    x = np.arange(100000, dtype=np.int64)  # (100000,)
    a = x.tolist()
    assert sum(v*v for v in a) == int(np.dot(x, x))
    class Plain:
        def __init__(self): self.x = 1; self.y = 2
    class Slotted:
        __slots__ = ('x', 'y')
        def __init__(self): self.x = 1; self.y = 2
    plain, slotted = Plain(), Slotted()
    result['performance'] = {'n': len(a),
        'python_squares': timed(lambda: sum(v*v for v in a)),
        'numpy_dot': timed(lambda: np.dot(x, x)),
        'plain_bytes_shallow_plus_dict': sys.getsizeof(plain)+sys.getsizeof(plain.__dict__),
        'slots_bytes_shallow': sys.getsizeof(slotted),
        'list_bytes_shallow': sys.getsizeof([v*v for v in a]),
        'generator_bytes_shallow': sys.getsizeof((v*v for v in a))}
    a, sizes = [], []
    old = sys.getsizeof(a)
    for i in range(100):
        a.append(i)
        size = sys.getsizeof(a)
        if size != old:
            sizes.append([i+1, size]); old = size
    result['list_resize_bytes'] = sizes
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--item', choices=['all', *SNIPPETS], default='all')
    parser.add_argument('--bench', action='store_true')
    parser.add_argument('--out', type=Path, default=ROOT/'work/day0/cs1')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.bench:
        data = benchmarks()
        (args.out/'benchmarks.json').write_text(json.dumps(data, indent=2)+'\n')
        print(json.dumps(data, indent=2))
    else:
        names = SNIPPETS if args.item == 'all' else [args.item]
        data = {name: run_item(name) for name in names}
        for name, output in data.items():
            print(f'[{name}]\n{output}')
        if args.item == 'all':
            (args.out/'items.json').write_text(json.dumps(data, indent=2)+'\n')


if __name__ == '__main__':
    main()
