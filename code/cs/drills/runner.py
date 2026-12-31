"""Inspect and test a CS1 drill or a reader's solve function."""
import argparse
import copy
import importlib.util
import inspect
import json
from pathlib import Path
import cs1_solutions as solutions


def main():
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['list', 'show', 'solution', 'test'])
    p.add_argument('id', nargs='?', default='all')
    p.add_argument('implementation', nargs='?', type=Path)
    args = p.parse_args()
    catalog = json.loads(Path(__file__).with_name('cs1_catalog.json').read_text())
    chosen = catalog if args.id == 'all' else [r for r in catalog if r['id'] == args.id.zfill(2)]
    if not chosen: p.error('unknown drill')
    custom = None
    if args.implementation:
        if args.action != 'test' or len(chosen) != 1:
            p.error('custom implementation requires test and one drill ID')
        spec = importlib.util.spec_from_file_location('reader_solution', args.implementation)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        custom = module.solve
    count = 0
    for r in chosen:
        fn = getattr(solutions, 'd'+r['id'])
        if args.action == 'list':
            print(r['id'], r['grade'], r['title'])
        elif args.action == 'show':
            print(r['title'], '\n'+r['contract'])
            print(json.dumps(r['cases'], indent=2))
        elif args.action == 'solution':
            print(r['idea'], '\n'+r['complexity'])
            print(inspect.getsource(fn))
            for name in fn.__code__.co_names:
                helper = fn.__globals__.get(name)
                if inspect.isfunction(helper) and helper.__module__ == 'cs1':
                    print(inspect.getsource(helper))
        else:
            for case in r['cases']:
                actual = (custom or fn)(*copy.deepcopy(case['args']))
                assert actual == case['expected'], (r['id'], case, actual)
                count += 1
    if args.action == 'test': print(f'{len(chosen)} drills, {count} cases passed')


if __name__ == '__main__': main()
