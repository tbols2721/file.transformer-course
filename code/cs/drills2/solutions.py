"""Reference answers; read README.md and attempt each contract first."""
from collections import Counter, OrderedDict, deque
from functools import cache
import bisect
import hashlib
import heapq
import itertools
import math
import random
import threading
from queue import Queue
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cs2


def d01_inversions(a):
    def sort(xs):
        if len(xs)<2: return list(xs),0
        m=len(xs)//2; l,x=sort(xs[:m]); r,y=sort(xs[m:])
        out=[]; i=j=0; count=x+y
        while i<len(l) and j<len(r):
            if l[i]<=r[j]: out.append(l[i]); i+=1
            else: out.append(r[j]); j+=1; count+=len(l)-i
        return out+l[i:]+r[j:],count
    return sort(a)[1]


def d02_merge_runs(runs):
    h=[]
    for i,run in enumerate(runs):
        if run: heapq.heappush(h,(run[0],i,0))
    out=[]
    while h:
        value,i,j=heapq.heappop(h); out.append(value)
        if j+1<len(runs[i]): heapq.heappush(h,(runs[i][j+1],i,j+1))
    return out


def d03_block_convolution(a,b,block):
    if block<=0: raise ValueError('positive block')
    if not len(a) or not len(b): return np.array([])
    out=np.zeros(len(a)+len(b)-1)
    for start in range(0,len(a),block):
        y=cs2.fft_convolve(a[start:start+block],b)
        out[start:start+len(y)]+=y
    return out


def d04_weighted_intervals(jobs):
    jobs=sorted(jobs,key=lambda x:x[1]); ends=[x[1] for x in jobs]; dp=[0]
    for i,(s,e,v) in enumerate(jobs):
        j=bisect.bisect_right(ends,s,0,i)
        dp.append(max(dp[-1],v+dp[j]))
    return dp[-1]


def d05_huffman_codes(weights):
    if not weights: return {}
    if any(w<0 for w in weights.values()): raise ValueError('negative weight')
    serial=itertools.count(); h=[(w,next(serial),k) for k,w in sorted(weights.items())]
    heapq.heapify(h)
    while len(h)>1:
        a,_,x=heapq.heappop(h); b,_,y=heapq.heappop(h)
        heapq.heappush(h,(a+b,next(serial),(x,y)))
    out={}
    def walk(node,prefix):
        if isinstance(node,str): out[node]=prefix or '0'
        else: walk(node[0],prefix+'0'); walk(node[1],prefix+'1')
    walk(h[0][2],''); return out


def d06_constrained_beam(tree,width,depth,forbidden):
    beam=[(1.,'')]
    for _ in range(depth):
        candidates=[(p*q,s+t) for p,s in beam for t,q in tree.get(s,[])
                    if not any(bad in s+t for bad in forbidden)]
        beam=sorted(candidates,key=lambda x:(-x[0],x[1]))[:width]
    return beam


def d07_edit_script(a,b):
    d=cs2.edit_table(a,b); i,j=len(a),len(b); ops=[]
    while i or j:
        if i and j and d[i,j]==d[i-1,j-1]+(a[i-1]!=b[j-1]):
            ops.append(('=' if a[i-1]==b[j-1] else 'S',a[i-1],b[j-1])); i-=1; j-=1
        elif i and d[i,j]==d[i-1,j]+1:
            ops.append(('D',a[i-1],'')); i-=1
        else: ops.append(('I','',b[j-1])); j-=1
    return list(reversed(ops))


def d08_lcs(a,b):
    d=cs2.lcs_table(a,b); i,j=len(a),len(b); out=[]
    while i and j:
        if a[i-1]==b[j-1]: out.append(a[i-1]); i-=1; j-=1
        elif d[i-1,j]>=d[i,j-1]: i-=1
        else: j-=1
    return ''.join(reversed(out))


def d09_knapsack_witness(items,C):
    @cache
    def solve(i,c):
        if i==len(items): return 0,()
        best=solve(i+1,c); w,v=items[i]
        if w<=c:
            score,ids=solve(i+1,c-w); candidate=(score+v,(i,)+ids)
            if candidate[0]>best[0]: best=candidate
        return best
    return solve(0,C)


def d10_palindrome_cuts(s):
    n=len(s); pal=[[False]*n for _ in range(n)]; d=[-1]+[n]*n
    for j in range(n):
        for i in range(j,-1,-1):
            pal[i][j]=s[i]==s[j] and (j-i<2 or pal[i+1][j-1])
            if pal[i][j]: d[j+1]=min(d[j+1],d[i]+1)
    return max(0,d[n])


def d11_word_break(s,words):
    words=set(words); prev={0:None}
    for end in range(1,len(s)+1):
        for start in range(end):
            if start in prev and s[start:end] in words:
                prev[end]=start; break
    if len(s) not in prev: return None
    out=[]; end=len(s)
    while end: start=prev[end]; out.append(s[start:end]); end=start
    return out[::-1]


def d12_coin_combinations(coins,amount):
    if amount<0 or any(c<=0 for c in coins): raise ValueError('invalid input')
    d=[1]+[0]*amount
    for c in sorted(set(coins)):
        for s in range(c,amount+1): d[s]+=d[s-c]
    return d[-1]


def d13_queens(n):
    out=[]
    def visit(cols,down,up,path):
        row=len(path)
        if row==n: out.append(tuple(path)); return
        for c in range(n):
            if c not in cols and row-c not in down and row+c not in up:
                visit(cols|{c},down|{row-c},up|{row+c},path+[c])
    visit(set(),set(),set(),[]); return out


def d14_word_search(board,word):
    if not word: return True
    if not board or not board[0]: return False
    rows,cols=len(board),len(board[0])
    def visit(r,c,i,seen):
        if not (0<=r<rows and 0<=c<cols) or (r,c) in seen or board[r][c]!=word[i]: return False
        if i+1==len(word): return True
        return any(visit(r+dr,c+dc,i+1,seen|{(r,c)}) for dr,dc in ((1,0),(-1,0),(0,1),(0,-1)))
    return any(visit(r,c,0,set()) for r in range(rows) for c in range(cols))


def d15_weighted_sample(weights,k,seed=0):
    if not 0<=k<=len(weights) or any(w<=0 for w in weights): raise ValueError('positive weights')
    rng=random.Random(seed)
    # Exponential race: smallest arrival times win. Return indices in arrival order.
    return [i for _,i in sorted((-math.log1p(-rng.random())/w,i) for i,w in enumerate(weights))[:k]]


def d16_minhash(values,rankings):
    if not values: raise ValueError('nonempty set')
    return tuple(min(rank[x] for x in values) for rank in rankings)


def d17_lsh(signatures,rows):
    if rows<=0: raise ValueError('positive rows')
    if signatures and (len({len(s) for s in signatures})!=1 or len(signatures[0])%rows):
        raise ValueError('equal signatures divisible by rows')
    buckets={}; pairs=set()
    for i,s in enumerate(signatures):
        for b in range(0,len(s),rows):
            key=(b,tuple(s[b:b+rows]))
            for j in buckets.get(key,[]): pairs.add((j,i))
            buckets.setdefault(key,[]).append(i)
    return sorted(pairs)


class D18CountingBloom:
    def __init__(self,m=64,k=3):
        self.filter=cs2.Bloom(m,k); self.counts=[0]*m; self.exact=Counter()
    def add(self,x):
        for p in self.filter.positions(x): self.counts[p]+=1
        self.exact[x]+=1
    def remove(self,x):
        if not self.exact[x]: raise KeyError(x)
        for p in self.filter.positions(x): self.counts[p]-=1
        self.exact[x]-=1
    def __contains__(self,x): return all(self.counts[p]>0 for p in self.filter.positions(x))


class D19CountMin:
    def __init__(self,width=16,depth=3):
        if width<=0 or depth<=0: raise ValueError('positive dimensions')
        self.width,self.depth=width,depth; self.table=[[0]*width for _ in range(depth)]
    def positions(self,x):
        return [int.from_bytes(hashlib.sha256(f'{r}:{x}'.encode()).digest(),'big')%self.width
                for r in range(self.depth)]
    def add(self,x,count=1):
        if count<0: raise ValueError('insertion only')
        for row,p in zip(self.table,self.positions(x)): row[p]+=count
    def query(self,x): return min(row[p] for row,p in zip(self.table,self.positions(x)))


def d20_thirds(a):
    candidates=cs2.misra_gries(a,3)
    return sorted(x for x in candidates if a.count(x)*3>len(a))


def d21_compensated_dot(a,b):
    if len(a)!=len(b): raise ValueError('different lengths')
    return cs2.kahan(np.float32(a)*np.float32(b))


def d22_sparse_power(n,edges,x,steps):
    x=np.asarray(x,dtype=float); norm=np.linalg.norm(x)
    if norm==0: raise ValueError('zero start')
    x=x/norm
    for _ in range(steps):
        y=np.zeros(n)
        for i,j,v in edges: y[i]+=v*x[j]
        norm=np.linalg.norm(y)
        if norm==0: raise ValueError('zero product')
        x=y/norm
    return x


def d23_matrix_power(A,n):
    if n<0: raise ValueError('nonnegative exponent')
    A=np.asarray(A); result=np.eye(len(A),dtype=A.dtype)
    while n:
        if n&1: result=result@A
        A=A@A; n>>=1
    return result


def d24_grid_path(grid,start,goal):
    rows,cols=len(grid),len(grid[0]); graph={}
    for r in range(rows):
        for c in range(cols):
            if grid[r][c]: continue
            graph[r,c]=[((r+dr,c+dc),1) for dr,dc in ((1,0),(-1,0),(0,1),(0,-1))
                        if 0<=r+dr<rows and 0<=c+dc<cols and not grid[r+dr][c+dc]]
    if start not in graph or goal not in graph: return math.inf
    return cs2.shortest(graph,start,goal,lambda p:abs(p[0]-goal[0])+abs(p[1]-goal[1]))


def d25_offline_deletions(n,edges,deletions,queries):
    """Answer (time,a,b), after first time deletions; distinct undirected edges/deletions."""
    norm=lambda e:tuple(sorted(e))
    edges={norm(e) for e in edges}; deletions=[norm(e) for e in deletions]
    if len(set(deletions))!=len(deletions) or not set(deletions)<=edges: raise ValueError('invalid deletions')
    if any(t<0 or t>len(deletions) for t,a,b in queries): raise ValueError('invalid query time')
    uf=cs2.UnionFind(n)
    for a,b in edges-set(deletions): uf.union(a,b)
    at={}
    for i,(t,a,b) in enumerate(queries): at.setdefault(t,[]).append((i,a,b))
    out=[False]*len(queries)
    for t in range(len(deletions),-1,-1):
        for i,a,b in at.get(t,[]): out[i]=uf.find(a)==uf.find(b)
        if t: uf.union(*deletions[t-1])
    return out


def d26_maxflow(capacity,source,sink):
    if source==sink: raise ValueError('distinct terminals')
    residual=[list(r) for r in capacity]; n=len(residual); total=0
    if any(c<0 for row in residual for c in row): raise ValueError('negative capacity')
    while True:
        parent={source:None}; q=deque([source])
        while q and sink not in parent:
            u=q.popleft()
            for v,c in enumerate(residual[u]):
                if c>0 and v not in parent: parent[v]=u; q.append(v)
        if sink not in parent: return total
        flow=math.inf; v=sink
        while v!=source: u=parent[v]; flow=min(flow,residual[u][v]); v=u
        v=sink
        while v!=source: u=parent[v]; residual[u][v]-=flow; residual[v][u]+=flow; v=u
        total+=flow


def d27_pagerank_dangling(adjacency,alpha=.85,steps=100):
    A=np.asarray(adjacency,dtype=float) # row is source, column is destination
    P=A.T.copy(); n=len(P)
    for j in range(n):
        total=P[:,j].sum(); P[:,j]=P[:,j]/total if total else np.ones(n)/n
    return cs2.pagerank(P,alpha,steps)


def d28_multi_pattern(text,patterns):
    return {p:cs2.rabin_karp(text,p) for p in patterns}


def d29_repeated(s):
    sa=cs2.suffix_array(s); best=''
    for i,j in zip(sa,sa[1:]):
        k=0
        while i+k<len(s) and j+k<len(s) and s[i+k]==s[j+k]: k+=1
        candidate=s[i:i+k]
        if len(candidate)>len(best) or (len(candidate)==len(best) and candidate<best): best=candidate
    return best


def d30_apply_bpe(tokens,merges):
    tokens=list(tokens)
    for a,b in merges:
        out=[]; i=0
        while i<len(tokens):
            if i+1<len(tokens) and tokens[i:i+2]==[a,b]: out.append(a+b); i+=2
            else: out.append(tokens[i]); i+=1
        tokens=out
    return tokens


def d31_deterministic_select(a,k):
    if not 0<=k<len(a): raise ValueError('invalid rank')
    if len(a)<=5: return sorted(a)[k]
    groups=[sorted(a[i:i+5]) for i in range(0,len(a),5)]
    medians=[g[len(g)//2] for g in groups]
    pivot=d31_deterministic_select(medians,len(medians)//2)
    lo=[x for x in a if x<pivot]; eq=[x for x in a if x==pivot]
    if k<len(lo): return d31_deterministic_select(lo,k)
    if k<len(lo)+len(eq): return pivot
    return d31_deterministic_select([x for x in a if x>pivot],k-len(lo)-len(eq))


def d32_nucleus_draw(prob,p,u):
    if not 0<=u<1: raise ValueError('uniform draw in [0,1)')
    ids=cs2.top_p(prob,p); masses=np.asarray(prob)[ids]; cumulative=np.cumsum(masses/masses.sum())
    return ids[min(len(ids)-1,int(np.searchsorted(cumulative,u,side='right')))]


def d33_pack_odd(values):
    return cs2.pack_int4(list(values)+([0] if len(values)%2 else [])),len(values)


def d34_pipeline(values,workers=2):
    if workers<1: raise ValueError('positive workers')
    q=Queue(maxsize=2); result=[None]*len(values); errors=[]; lock=threading.Lock()
    def work():
        while True:
            job=q.get()
            try:
                if job is None: return
                i,x=job; result[i]=x*x
            except Exception as e:
                with lock: errors.append(e)
            finally: q.task_done()
    threads=[threading.Thread(target=work) for _ in range(workers)]
    for t in threads: t.start()
    for job in enumerate(values): q.put(job)
    for _ in threads: q.put(None)
    q.join()
    for t in threads: t.join()
    if errors: raise errors[0]
    return result


class D35SingleFlight:
    """Concurrent same-key misses compute once. Exceptions notify waiters and permit retry."""
    def __init__(self):
        self.values={}; self.pending=set(); self.condition=threading.Condition()
    def get(self,key,compute):
        with self.condition:
            while key in self.pending: self.condition.wait()
            if key in self.values: return self.values[key]
            self.pending.add(key)
        try: result=compute()
        except BaseException:
            with self.condition: self.pending.remove(key); self.condition.notify_all()
            raise
        with self.condition:
            self.values[key]=result; self.pending.remove(key); self.condition.notify_all()
        return result


class D36WeightedLRU:
    def __init__(self,budget):
        if budget<0: raise ValueError('nonnegative budget')
        self.budget=budget; self.used=0; self.data=OrderedDict()
    def get(self,key):
        if key not in self.data: return None
        self.data.move_to_end(key); return self.data[key][0]
    def put(self,key,value,weight):
        if weight<0: raise ValueError('nonnegative weight')
        if key in self.data: self.used-=self.data.pop(key)[1]
        if weight>self.budget: return
        self.data[key]=(value,weight); self.used+=weight
        while self.used>self.budget: self.used-=self.data.popitem(last=False)[1][1]


class D37SlidingLimiter:
    def __init__(self,limit,window):
        if limit<1 or window<=0: raise ValueError('positive parameters')
        self.limit,self.window=limit,window; self.q=deque(); self.last=-math.inf
    def allow(self,now):
        if now<self.last: raise ValueError('time reversed')
        self.last=now
        while self.q and self.q[0]<=now-self.window: self.q.popleft()
        if len(self.q)==self.limit: return False
        self.q.append(now); return True


def d38_virtual_ring(servers,replicas):
    if replicas<1: raise ValueError('positive replicas')
    return sorted((int.from_bytes(hashlib.sha256(f'{s}:{i}'.encode()).digest(),'big'),s)
                  for s in sorted(set(servers)) for i in range(replicas))


def d39_window_medians(a,k):
    if not 1<=k<=len(a): raise ValueError('invalid window')
    window=sorted(a[:k]); out=[]
    for i in range(k,len(a)+1):
        out.append(window[k//2] if k%2 else (window[k//2-1]+window[k//2])/2)
        if i<len(a): window.pop(bisect.bisect_left(window,a[i-k])); bisect.insort(window,a[i])
    return out


def d40_shortest_superstring(words):
    words=sorted(set(words)); words=[w for w in words if not any(w!=v and w in v for v in words)]
    if not words: return ''
    n=len(words); overlap={}
    for i,a in enumerate(words):
        for j,b in enumerate(words):
            overlap[i,j]=max(k for k in range(min(len(a),len(b))+1) if a.endswith(b[:k]))
    dp={(1<<i,i):w for i,w in enumerate(words)}
    for mask in range(1,1<<n):
        for last in range(n):
            if (mask,last) not in dp: continue
            for j in range(n):
                if mask>>j&1: continue
                key=(mask|1<<j,j); candidate=dp[mask,last]+words[j][overlap[last,j]:]
                if key not in dp or (len(candidate),candidate)<(len(dp[key]),dp[key]): dp[key]=candidate
    return min((dp[(1<<n)-1,j] for j in range(n)),key=lambda s:(len(s),s))
