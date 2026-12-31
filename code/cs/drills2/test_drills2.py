import itertools
import math
from pathlib import Path
import random
import sys
import threading
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import solutions as s
import numpy as np
import pytest


def test_01():
    for a in itertools.product(range(3),repeat=5):
        assert s.d01_inversions(a)==sum(a[i]>a[j] for i in range(5) for j in range(i+1,5))

def test_02():
    assert s.d02_merge_runs([[],[1,4],[1,2,5]])==[1,1,2,4,5]
    assert s.d02_merge_runs([])==[]

def test_03():
    for block in [1,2,4,9]:
        np.testing.assert_allclose(s.d03_block_convolution([1,2,3,4],[2,-1,3],block),np.convolve([1,2,3,4],[2,-1,3]),atol=1e-12)

def test_04():
    jobs=[(0,3,9),(0,1,2),(1,2,3),(3,4,5)]
    best=0
    for mask in range(1<<len(jobs)):
        chosen=sorted(jobs[i] for i in range(len(jobs)) if mask>>i&1)
        if all(a[1]<=b[0] for a,b in zip(chosen,chosen[1:])): best=max(best,sum(x[2] for x in chosen))
    assert s.d04_weighted_intervals(jobs)==best
    assert s.d04_weighted_intervals([])==0

def test_05():
    weights={'a':5,'b':2,'c':1,'d':1}; codes=s.d05_huffman_codes(weights)
    assert sum(weights[x]*len(c) for x,c in codes.items())==15
    assert all(not b.startswith(a) for x,a in codes.items() for y,b in codes.items() if x!=y)
    assert s.d05_huffman_codes({'a':1})=={'a':'0'}

def test_06():
    tree={'':[('a',.6),('b',.4)],'a':[('x',1.)],'b':[('x',1.)]}
    assert s.d06_constrained_beam(tree,1,2,['a'])==[(.4,'bx')]

def test_07():
    for a,b in [('cat','cut'),('','abc'),('abc',''),('kitten','sitting')]:
        ops=s.d07_edit_script(a,b)
        assert ''.join(x for _,x,y in ops)==a
        assert ''.join(y for _,x,y in ops)==b
        assert sum(op!='=' for op,x,y in ops)==s.cs2.edit_table(a,b)[-1,-1]

def test_08():
    assert s.d08_lcs('abc','ac')=='ac'
    assert s.d08_lcs('','abc')==''

def test_09():
    value,ids=s.d09_knapsack_witness([(2,3),(3,4),(4,5)],5)
    assert value==7 and set(ids)=={0,1}
    assert s.d09_knapsack_witness([],0)==(0,())

def test_10():
    assert [s.d10_palindrome_cuts(x) for x in ['','a','aab','abba','abc']]==[0,0,1,0,2]

def test_11():
    assert s.d11_word_break('abc',{'a','bc'})==['a','bc']
    assert s.d11_word_break('ab',{'a'}) is None
    assert s.d11_word_break('',set())==[]

def test_12():
    assert s.d12_coin_combinations([1,2,2,5],5)==4
    assert s.d12_coin_combinations([],0)==1
    assert s.d12_coin_combinations([2],3)==0

def test_13():
    solutions=s.d13_queens(4); assert len(solutions)==2
    for cols in solutions:
        assert len(set(cols))==4
        assert len({r-c for r,c in enumerate(cols)})==4
        assert len({r+c for r,c in enumerate(cols)})==4
    assert s.d13_queens(0)==[()]

def test_14():
    assert s.d14_word_search(['ab','cd'],'abd')
    assert not s.d14_word_search(['ab','cd'],'aba')
    assert s.d14_word_search([],'')

def test_15():
    assert s.d15_weighted_sample([1,2,3],2)==s.d15_weighted_sample([1,2,3],2)
    assert len(set(s.d15_weighted_sample([1,2,3],3)))==3
    with pytest.raises(ValueError): s.d15_weighted_sample([0],1)
    # Exponential-race scale invariance for identical random draws.
    assert s.d15_weighted_sample([1,3,7],2)==s.d15_weighted_sample([10,30,70],2)

def test_16():
    ranks=[{1:0,2:1,3:2},{1:2,2:0,3:1}]
    assert s.d16_minhash({1,2},ranks)==(0,0)
    assert s.d16_minhash({2,3},ranks)==(1,0)

def test_17():
    assert s.d17_lsh([(1,2,3,4),(1,2,8,9),(0,0,3,4)],2)==[(0,1),(0,2)]
    with pytest.raises(ValueError): s.d17_lsh([(1,2,3)],2)

def test_18():
    f=s.D18CountingBloom(m=1,k=3); f.add('a'); f.add('a'); f.add('b'); f.remove('a')
    assert 'a' in f and 'b' in f
    f.remove('a'); assert 'b' in f
    with pytest.raises(KeyError): f.remove('a')
    f.remove('b'); assert 'b' not in f

def test_19():
    f=s.D19CountMin(width=2)
    for x in 'abracadabra': f.add(x)
    assert all(f.query(x)>='abracadabra'.count(x) for x in set('abracadabra'))
    with pytest.raises(ValueError): f.add('a',-1)

def test_20():
    for a in itertools.product(range(3),repeat=5):
        assert s.d20_thirds(a)==sorted(x for x in set(a) if a.count(x)*3>len(a))

def test_21():
    a=[1e8]+[1]*8
    assert s.d21_compensated_dot(a,[1]*9)==100000008
    with pytest.raises(ValueError): s.d21_compensated_dot([1],[])

def test_22():
    np.testing.assert_allclose(s.d22_sparse_power(2,[(0,0,2),(1,1,1)],[1,1],2),np.array([4,1])/np.sqrt(17))
    with pytest.raises(ValueError): s.d22_sparse_power(2,[],[1,1],1)

def test_23():
    A=np.array([[1,1],[1,0]],dtype=np.int64)
    for n in range(12): np.testing.assert_array_equal(s.d23_matrix_power(A,n),np.linalg.matrix_power(A,n))

def test_24():
    assert s.d24_grid_path([[0,1,0],[0,0,0]],(0,0),(0,2))==4
    assert math.isinf(s.d24_grid_path([[0,1,0]],(0,0),(0,2)))

def test_25():
    assert s.d25_offline_deletions(3,[(0,1),(1,2)],[(1,2)],[(0,0,2),(1,0,2),(1,0,1)])==[True,False,True]

def test_26():
    rng=random.Random(0)
    for _ in range(20):
        n=5; c=[[0 if i==j else rng.randrange(4) for j in range(n)] for i in range(n)]
        # Enumerate every source/sink cut; independently check the max-flow value.
        cut=min(sum(c[i][j] for i in range(n) for j in range(n) if i in S and j not in S)
                for mask in range(1<<(n-2)) for S in [{0}|{i+1 for i in range(n-2) if mask>>i&1}])
        assert s.d26_maxflow(c,0,n-1)==cut

def test_27():
    p=s.d27_pagerank_dangling([[0,1],[0,0]])
    P=np.array([[0,.5],[1,.5]])
    np.testing.assert_allclose(p,.85*P@p+.075,atol=1e-10)

def test_28():
    assert s.d28_multi_pattern('ababa',['aba','ba','z'])=={'aba':[0,2],'ba':[1,3],'z':[]}

def test_29():
    assert s.d29_repeated('banana')=='ana'
    assert s.d29_repeated('aaaa')=='aaa'
    assert s.d29_repeated('')==''

def test_30():
    assert s.d30_apply_bpe(list('abab'),[('a','b'),('ab','ab')])==['abab']
    assert s.d30_apply_bpe(list('aaa'),[('a','a')])==['aa','a']

def test_31():
    rng=random.Random(0)
    for n in range(1,80):
        a=[rng.randrange(10) for _ in range(n)]
        for k in [0,n//2,n-1]: assert s.d31_deterministic_select(a,k)==sorted(a)[k]

def test_32():
    assert s.d32_nucleus_draw([.5,.3,.2],.7,0)==0
    assert s.d32_nucleus_draw([.5,.3,.2],.7,.9)==1
    assert s.d32_nucleus_draw([.5,.3,.2],.5,.999)==0

def test_33():
    for n in range(9):
        a=[i-8 for i in range(n)]; packed,length=s.d33_pack_odd(a)
        assert s.cs2.unpack_int4(packed)[:length]==a
        assert len(packed)==(n+1)//2

def test_34():
    assert s.d34_pipeline(list(range(30)),3)==[i*i for i in range(30)]
    assert s.d34_pipeline([],2)==[]
    with pytest.raises(TypeError): s.d34_pipeline([1,None,3],2)

def test_35():
    c=s.D35SingleFlight(); calls=[]; out=[]; barrier=threading.Barrier(8)
    def compute(): calls.append(1); time.sleep(.01); return 42
    def work(): barrier.wait(timeout=10); out.append(c.get('x',compute))
    ts=[threading.Thread(target=work) for _ in range(8)]
    for t in ts: t.start()
    for t in ts: t.join(timeout=10)
    assert not any(t.is_alive() for t in ts)
    assert calls==[1] and out==[42]*8
    with pytest.raises(ZeroDivisionError): c.get('bad',lambda:1/0)
    assert c.get('bad',lambda:7)==7

def test_36():
    c=s.D36WeightedLRU(5); c.put('a',1,3); c.put('b',2,2); assert c.get('a')==1
    c.put('c',3,3); assert list(c.data)==['c'] and c.used==3
    c.put('c',4,8); assert c.used==0 and not c.data

def test_37():
    c=s.D37SlidingLimiter(2,1)
    assert [c.allow(t) for t in [0,0,.5,1,1]]==[True,True,False,True,True]
    with pytest.raises(ValueError): c.allow(.9)

def test_38():
    ring=s.d38_virtual_ring(['A','B'],3)
    assert len(ring)==6 and ring==s.d38_virtual_ring(['B','A'],3)
    new=s.d38_virtual_ring(['A','B','C'],3)
    for key in [p for p,_ in new]:
        old_owner=s.cs2.ring_owner(ring,key); owner=s.cs2.ring_owner(new,key)
        assert owner==old_owner or owner=='C'

def test_39():
    a=[2,1,4,4,0,9]
    for k in range(1,len(a)+1):
        np.testing.assert_array_equal(s.d39_window_medians(a,k),[np.median(a[i:i+k]) for i in range(len(a)-k+1)])

def test_40():
    assert s.d40_shortest_superstring(['abc','bcd','cde'])=='abcde'
    assert s.d40_shortest_superstring(['ab','b','ab'])=='ab'
    assert s.d40_shortest_superstring([])==''
    # Compare length with a brute-force permutation construction on small words.
    for words in [['ab','ba','ac'],['cat','atg','tgc'],['aa','ab','bb']]:
        candidates=[]
        for perm in itertools.permutations(words):
            text=perm[0]
            for word in perm[1:]:
                if word in text: continue
                overlap=max(k for k in range(len(word)+1) if text.endswith(word[:k]))
                text+=word[overlap:]
            candidates.append(text)
        result=s.d40_shortest_superstring(words)
        assert all(w in result for w in words)
        assert len(result)==min(map(len,candidates))
