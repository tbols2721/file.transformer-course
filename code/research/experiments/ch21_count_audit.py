"""Audit the vocabulary hypothesis without running the source's unguarded demos."""
import ast
from rt3_common import ROOT, cli


def run(smoke=False):
    """Execute the actual params function from Chapter 21 and sweep tied vocabulary size."""
    path = ROOT / 'code/14_paper_checks.py'
    tree = ast.parse(path.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'params')
    scope = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), 'exec'), scope)
    params = scope['params']
    rows = []
    for vocab in [37000, 41000]:
        for name, reported, kw in [('base', 65000000, {}),
                ('big', 213000000, dict(d=1024, dff=4096, h=16))]:
            count = params(V=vocab, **kw)
            rows.append(dict(model=name, vocab=vocab, computed=count,
                             table3_rounded=reported, gap=reported-count))
    return rows


def main(argv=None):
    return cli(run, 21, ['code/14_paper_checks.py'], argv)

if __name__ == '__main__':
    main()
