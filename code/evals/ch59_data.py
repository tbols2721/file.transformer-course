"""Authored fixtures, explicitly NOT human annotations or public benchmarks."""
import json
from pathlib import Path


def pairs():
    rows=[]
    # Five independently checkable task families; 10 arithmetic settings each.
    for i in range(10):
        cases=[(f'What is {i+2} plus {i+3}?',str(2*i+5),str(2*i+6)),
               (f'What is {i+2} times 3?',str(3*(i+2)),str(3*(i+2)+1)),
               (f'How many elements are in {list(range(i+1))}?',str(i+1),str(i+2)),
               (f'Return the smaller integer: {i+4}, {i+9}.',str(i+4),str(i+9)),
               (f'Is {2*i+2} even? Answer yes or no.','yes','no')]
        for j,(q,good,bad) in enumerate(cases):
            idx=len(rows); tie=idx%5==4
            a,b=(good,good) if tie else ((good,bad) if idx%2==0 else (bad,good))
            rows.append(dict(id=f'pair{idx:02}',question=q,a=a,b=b,
                reference='TIE' if tie else ('A' if a==good else 'B'),
                rationale='Both answers satisfy the exact request.' if tie else f'The exact reference answer is {good}.',
                family=j,label_source='AI-authored deterministic reference, not a human label',
                human_1=None,human_2=None,human_3=None))
    return rows


def problems():
    # Tests are withheld from prompts, not secret from readers of this source.
    specs=[
    ('sum_list','Return the sum of the numbers in x.',[[[],0],[[1,-2,4],3],[[0],0]],'sum(x)'),
    ('length','Return the number of elements of x.',[[[],0],[[1,2,3],3],[['a'],1]],'len(x)'),
    ('reverse','Return x in reverse order.',[['abc','cba'],['',''],['a','a']],'x[::-1]'),
    ('absolute','Return the absolute value of number x.',[[-7,7],[0,0],[4,4]],'abs(x)'),
    ('square','Return x squared.',[[-3,9],[0,0],[5,25]],'x*x'),
    ('cube','Return x cubed.',[[-2,-8],[0,0],[3,27]],'x*x*x'),
    ('even','Return whether integer x is even as a bool.',[[4,True],[3,False],[0,True]],'x%2==0'),
    ('odd','Return whether integer x is odd as a bool.',[[4,False],[3,True],[-1,True]],'x%2!=0'),
    ('minimum','Return the smallest number in nonempty x.',[[[3,1,2],1],[[-2,-9],-9],[[0],0]],'min(x)'),
    ('maximum','Return the largest number in nonempty x.',[[[3,1,2],3],[[-2,-9],-2],[[0],0]],'max(x)'),
    ('sorted','Return numbers in x sorted ascending.',[[[3,1,2],[1,2,3]],[[],[]],[[2,2],[2,2]]],'sorted(x)'),
    ('unique_count','Return the number of distinct elements in x.',[[[1,1,2],2],[[],0],[[0,0],1]],'len(set(x))'),
    ('positives','Return a list of values in x strictly greater than zero, preserving order.',[[[-1,0,2],[2]],[[],[]],[[2,1],[2,1]]],'[v for v in x if v>0]'),
    ('negatives','Return a list of negative values in x, preserving order.',[[[-1,0,2],[-1]],[[],[]],[[-2,-1],[-2,-1]]],'[v for v in x if v<0]'),
    ('double','Return a list of twice each number in x.',[[[1,-2],[2,-4]],[[],[]],[[0],[0]]],'[2*v for v in x]'),
    ('sum_squares','Return the sum of squared numbers in x.',[[[2,3],13],[[],0],[[-2],4]],'sum(v*v for v in x)'),
    ('count_zero','Return the number of zeros in x.',[[[0,1,0],2],[[],0],[[1],0]],'sum(v==0 for v in x)'),
    ('all_positive','Return whether every number in x is strictly positive; empty is True.',[[[1,2],True],[[0,1],False],[[],True]],'all(v>0 for v in x)'),
    ('any_negative','Return whether any number in x is negative.',[[[1,-1],True],[[0,1],False],[[],False]],'any(v<0 for v in x)'),
    ('last','Return the last element of nonempty x.',[[[1,2],2],[['a'],'a'],[[0],0]],'x[-1]'),
    ('first','Return the first element of nonempty x.',[[[1,2],1],[['a'],'a'],[[0],0]],'x[0]'),
    ('drop_first','Return x with its first element removed.',[[[1,2],[2]],[[],[]],[[0],[]]],'x[1:]'),
    ('drop_last','Return x with its last element removed.',[[[1,2],[1]],[[],[]],[[0],[]]],'x[:-1]'),
    ('palindrome','Return whether string x equals its reverse.',[['aba',True],['ab',False],['',True]],'x==x[::-1]'),
    ('join_chars','Return the concatenation of the strings in list x.',[[['a','b'],'ab'],[[],''],[['x'],'x']],"''.join(x)"),
    ('lower','Return lowercase string x.',[['AbC','abc'],['',''],['123','123']],'x.lower()'),
    ('upper','Return uppercase string x.',[['AbC','ABC'],['',''],['123','123']],'x.upper()'),
    ('strip','Return x with leading and trailing whitespace removed.',[[' a ','a'],['',''],[' a b ','a b']],'x.strip()'),
    ('words','Return the whitespace-delimited words of x as a list.',[['a  b',['a','b']],['',[]],[' a ',['a']]],'x.split()'),
    ('count_a','Return the number of lowercase a characters in x.',[['banana',3],['',0],['A',0]],"x.count('a')")]
    return [dict(id=f'code{i:02}',name=name,prompt=f'Write Python function solve(x). {desc} Return only Python code, no explanation.',tests=tests,reference=f'def solve(x):\n    return {ref}\n') for i,(name,desc,tests,ref) in enumerate(specs)]


def write_data(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    for name,rows in [('pairs',pairs()),('problems',problems())]:
        (out/f'{name}.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(f'authored_pairs={len(pairs())} human_labels=0 code_problems={len(problems())}')

if __name__=='__main__':write_data('work/chapters/ch59/data')  # yours; the reference copy is runs/59/data
