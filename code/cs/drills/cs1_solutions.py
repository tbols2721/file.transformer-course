"""Reference solutions; read a drill before inspecting its implementation."""
from collections import Counter, deque, OrderedDict
import heapq
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cs1 import (lower_bound, merge_sort, kmp, bfs, dfs, topo, dijkstra,
                components, trie, longest_prefix, counting_sort, radix, windows)


def d01(a):
    return sum(x > 0 for x in a)


def d02(a):
    out = [0]
    for x in a: out.append(out[-1] + x)
    return out


def d03(a):
    best = None
    for x in a:
        if best is None or x > best: best = x
    return best


def d04(a, x):
    for i, value in enumerate(a):
        if value == x: return i
    return -1


def d05(a):
    a = list(a)
    lo, hi = 0, len(a)-1
    while lo < hi:
        a[lo], a[hi] = a[hi], a[lo]
        lo += 1; hi -= 1
    return a


def d06(a):
    out = []
    for x in a:
        if not out or x != out[-1]: out.append(x)
    return out


def d07(a, shift):
    if not a: return []
    k = shift % len(a)
    return a[-k:] + a[:-k] if k else list(a)


def d08(a, b):
    out, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        if a[i] <= b[j]: out.append(a[i]); i += 1
        else: out.append(b[j]); j += 1
    return out + a[i:] + b[j:]


def d09(text):
    stack = []
    closing = {')': '(', ']': '[', '}': '{'}
    for c in text:
        if c in '([{': stack.append(c)
        elif not stack or stack.pop() != closing[c]: return False
    return not stack


def d10(ops):
    stack, out = [], []
    for op in ops:
        if op[0] == 'push':
            x = op[1]
            stack.append((x, min(x, stack[-1][1]) if stack else x))
        elif op[0] == 'pop': out.append(stack.pop()[0])
        else: out.append(stack[-1][1])
    return out


def d11(ops):
    incoming, outgoing, result = [], [], []
    for op in ops:
        if op[0] == 'put': incoming.append(op[1])
        else:
            if not outgoing:
                while incoming: outgoing.append(incoming.pop())
            result.append(outgoing.pop())
    return result


def d12(a):
    freq = Counter(a)
    return next((x for x in a if freq[x] == 1), None)


def d13(a, target):
    seen = {}
    for i, x in enumerate(a):
        if target-x in seen: return [seen[target-x], i]
        seen.setdefault(x, i)
    return None


def d14(words):
    groups = {}
    for word in words:
        groups.setdefault(''.join(sorted(word)), []).append(word)
    return list(groups.values())


def d15(a, b):
    counts = Counter(b)
    out = []
    for x in a:
        if counts[x]: out.append(x); counts[x] -= 1
    return out


def d16(parts): return ''.join(parts)


def d17(text, pattern): return kmp(text, pattern)


def d18(text):
    last, left, best = {}, 0, 0
    for right, c in enumerate(text):
        left = max(left, last.get(c, -1)+1)
        last[c] = right
        best = max(best, right-left+1)
    return best


def d19(nodes, head):
    previous = None
    while head is not None:
        following = nodes[head][1]
        nodes[head][1] = previous
        previous, head = head, following
    return [nodes, previous]


def d20(next_indices, head):
    slow = fast = head
    while fast is not None and next_indices[fast] is not None:
        slow = next_indices[slow]
        fast = next_indices[next_indices[fast]]
        if slow == fast: return True
    return False


def d21(tree):
    if tree is None: return []
    return d21(tree[1]) + [tree[0]] + d21(tree[2])


def d22(tree):
    def valid(t, lo, hi):
        if t is None: return True
        x, left, right = t
        return lo < x < hi and valid(left, lo, x) and valid(right, x, hi)
    return valid(tree, float('-inf'), float('inf'))


def d23(tree):
    if tree is None: return 0
    q, depth = deque([tree]), 0
    while q:
        for _ in range(len(q)):
            _, left, right = q.popleft()
            if left is not None: q.append(left)
            if right is not None: q.append(right)
        depth += 1
    return depth


def d24(a, k): return heapq.nlargest(k, a)


def d25(lists): return list(heapq.merge(*lists))


def d26(g, source):
    distances = bfs(dict(enumerate(g)), source)
    return [distances.get(i, -1) for i in range(len(g))]


def d27(g, source): return dfs(dict(enumerate(g)), source)


def d28(g): return topo(dict(enumerate(g)))


def d29(g, source):
    dist = dijkstra(dict(enumerate(g)), source)
    return [None if dist[i] == float('inf') else dist[i] for i in range(len(g))]


def d30(g): return components(dict(enumerate(g)))


def d31(words, text): return longest_prefix(trie(words), text)


def d32(a): return merge_sort(a)


def d33(a, k): return counting_sort(a, k)


def d34(a): return radix(a)


def d35(records): return sorted(records, key=lambda r: r[0])


def d36(a, x): return lower_bound(a, x)


def d37(a, target):
    lo, hi = 0, len(a)
    while lo < hi:
        mid = (lo+hi)//2
        if a[mid] <= target: lo = mid+1
        else: hi = mid
    return lo - lower_bound(a, target)


def d38(a, k): return windows(a, k)


def d39(a, k):
    q, out = deque(), []
    for i, x in enumerate(a):
        while q and q[0] <= i-k: q.popleft()
        while q and a[q[-1]] <= x: q.pop()
        q.append(i)
        if i >= k-1: out.append(a[q[0]])
    return out


def d40(capacity, ops):
    cache, out = OrderedDict(), []
    for op in ops:
        key = op[1]
        if op[0] == 'get':
            if key not in cache: out.append(None)
            else:
                cache.move_to_end(key); out.append(cache[key])
        else:
            cache[key] = op[2]; cache.move_to_end(key)
            if len(cache) > capacity: cache.popitem(last=False)
    return out
