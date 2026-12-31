"""Extract the Chapter 19 model and optimizer into a standalone local package."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

def build(out: Path) -> None:
    package = out / 'src/lab_gpt_public'
    package.mkdir(parents=True, exist_ok=True)
    source = ROOT / 'code/lab_gpt'
    model = (source / 'my_gpt.py').read_text()
    (package / 'model.py').write_text(model)
    train = (source / 'train_gpt.py').read_text()
    parts = [ast.get_source_segment(train, node) for node in ast.parse(train).body
             if isinstance(node, ast.FunctionDef) and node.name == 'make_optimizer']
    (package / 'optim.py').write_text('"""Optimizer extracted unchanged from Chapter 19."""\nimport torch\n\n' + '\n\n'.join(parts) + '\n')
    manifest = {name: hashlib.sha256((source / name).read_bytes()).hexdigest()
                for name in ('my_gpt.py', 'train_gpt.py')}
    (out / 'upstream.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('extracted model.py and optim.py; upstream hashes recorded')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'work/chapters/ch50/lab_gpt_public')
    build(parser.parse_args().out)
