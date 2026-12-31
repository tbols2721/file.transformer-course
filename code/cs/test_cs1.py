"""Independent finite-case and property checks; timing is not a test oracle."""
import itertools
import math
from pathlib import Path
import random
import re
import pytest
import cs1

EXPECTED = {
'algorithm':'8 3', 'ram':'3 8 24', 'invariant':'[0, 3, 2, 6]',
'asymptotic':'[14, 19, 24, 29, 34]\nTrue',
'recurrence':'24 3\n[1, 2, 3, 4]', 'array':'4 4 12\n[0, 4, 8]',
'stack':'4 1 3','queue':'3\n[1, 4, 2]',
'hash':'[[], [1, 5, 9], [], []] 0.75',
'dict':"[('a', 3), ('b', 4)] [1, 2]",'string':'attention\n[2, 5, 9]',
'search':'2\nabac 2','bst':'[3, 1, 2]', 'balanced':'[1, 2, 4, 7, 12, 20]',
'traversal':'[1, 2, 3]','heap':'[1, 2, 3, 4]\n[1, 2, 3, 4]',
'graph':'[1, 2, 1, 0]\n2 16','bfs':'{0: 0, 1: 1, 2: 1, 3: 2}\n[0, 1, 3, 2]',
'dfs':'[0, 1, 3, 2]\n4',
'topo':"['x', 'a', 'b', 'loss'] ['loss', 'b', 'a', 'x']",
'dijkstra':'{0: 0, 1: 3, 2: 1, 3: inf}', 'components':'[[0, 1], [2, 3], [4]]\n3',
'trie':'at\nNone','sorting':'[1, 2, 3, 4]\n24 5',
'radix':'[0, 1, 2, 2]\n[12, 13, 21, 21]',
'stability':"[(1, 'b'), (2, 'a'), (2, 'c')]\n[1, 0, 2]",
'binary':'1 4\n[0, 0, 1, 3]','window':'(1, 2)\n[3, 6, 11]',
'layout':'(3, 1) (1, 3) (2, 1)\nTrue False',
'linked':"{'A': [3, 'X'], 'B': [4, None], 'X': [1, 'B']}"
}

@pytest.mark.parametrize('name',cs1.SNIPPETS)
def test_every_item(name):
    output = cs1.run_item(name)
    if name in EXPECTED:
        assert output == EXPECTED[name]
    elif name == 'performance':
        lines = output.splitlines()
        assert lines[0] == '0 [1, 4, 9] []'
        assert int(lines[1]) > 0  # runner may change interpreter recursion limit
    elif name == 'growth':
        rows = [line.split() for line in output.splitlines()]
        assert [int(row[0]) for row in rows] == [1000,10000,100000,1000000,10000000]
        assert all(int(row[2]) == int(row[0])**2 for row in rows)
    elif name == 'dynamic':
        assert output.endswith('\n15')
        assert cs1.doubling(8)[-1] == (8,8,7)
    else:
        pytest.fail('item lacks an independent check')


def test_doubling_bound():
    for n in range(1,300):
        trace = cs1.doubling(n)
        assert trace[-1][2] < 2*n
        assert all(size <= capacity < 2*size for size,capacity,_ in trace)


def test_search_exhaustive():
    words = [''.join(x) for n in range(6) for x in itertools.product('ab',repeat=n)]
    for text in words:
        for pattern in words:
            assert cs1.kmp(text,pattern) == text.find(pattern)


def test_sort_and_bounds():
    rng = random.Random(0)
    for n in range(50):
        a = [rng.randrange(-4,5) for _ in range(n)]
        ordered = sorted(a)
        assert cs1.merge_sort(a) == ordered
        for target in range(-5,6):
            p = cs1.lower_bound(ordered,target)
            assert all(x < target for x in ordered[:p])
            assert all(x >= target for x in ordered[p:])


def test_graph_errors_and_unreachable():
    with pytest.raises(ValueError): cs1.topo({0:[1],1:[0]})
    with pytest.raises(ValueError): cs1.dijkstra({0:[(1,-1)],1:[]},0)
    assert cs1.bfs({0:[],1:[]},0) == {0:0}
    assert cs1.components({}) == []
    assert cs1.longest_prefix(cs1.trie(['']), 'a') == ''


def test_dijkstra_against_bellman_ford():
    rng = random.Random(2)
    for n in range(1,12):
        g = {u:[(v,rng.randrange(6)) for v in range(n) if rng.random()<0.2] for u in range(n)}
        expected = {u:math.inf for u in g}; expected[0] = 0
        for _ in range(n-1):
            for u, edges in g.items():
                for v,w in edges: expected[v] = min(expected[v],expected[u]+w)
        assert cs1.dijkstra(g,0) == expected


def test_chapter_snippets_and_structure():
    path = cs1.ROOT/'tutorial/00_cs_foundations_1_complexity_and_data_structures.md'
    text = path.read_text()
    blocks = re.findall(r'```python\n(.*?)\n```',text,re.S)
    assert blocks == list(cs1.SNIPPETS.values())
    for key in cs1.SNIPPETS: assert f'id="{key}"' in text
    for label in ['Definition.','Why it exists / intuition.','Worked example, by hand.',
                  'In Python.','Common mistakes.','Where you will use this.','Exercises.']:
        assert text.count('**'+label+'**') == len(cs1.SNIPPETS)
    assert text.count('<summary>Solutions</summary>') == len(cs1.SNIPPETS)
