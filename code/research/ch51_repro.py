"""CPU reproduction and test-design experiment for pytorch/pytorch#130861."""
import argparse
import contextlib
import io
import json
from pathlib import Path


def experiment():
    import torch
    from torch.fx import GraphModule, Tracer

    class Inner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(1, 1)

        def forward(self, x):  # x: (B, 1)
            return x + self.linear(x)  # (B, 1)

    class Outer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = Inner()

        def forward(self, x):  # x: (B, 1)
            return x + self.inner(x)  # (B, 1)

    torch.manual_seed(0)
    model = Outer()
    x = torch.ones(1, 1)  # (B=1, D=1)
    rows = []
    for recording, forward_only in ((False, False), (True, False), (True, True)):
        tracer = Tracer()
        tracer.record_stack_traces = recording
        tracer._record_forward_stack_traces_only = forward_only
        graph = GraphModule(model, tracer.trace(model))
        with contextlib.redirect_stdout(io.StringIO()):
            readable = graph.print_readable()
        checks = ["code: return x + self.linear(x)", "code: return x + self.inner(x)"]
        rows.append({
            'record_stack_traces': recording,
            'forward_only_prototype': forward_only,
            'numerical_equal': bool(torch.equal(model(x), graph(x))),
            'user_lines_in_raw_stacks': sum(any(line.removeprefix('code: ') in (n.stack_trace or '') for n in graph.graph.nodes) for line in checks),
            'user_lines_in_readable': sum(line in readable for line in checks),
        })
    return {'torch': torch.__version__, 'device': 'cpu', 'seed': 0, 'rows': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--require-readable', choices=['ordinary', 'prototype'])
    args = parser.parse_args()
    result = experiment()
    text = json.dumps(result, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + '\n')
    print(text)
    if args.require_readable:
        row = result['rows'][1 if args.require_readable == 'ordinary' else 2]
        if row['user_lines_in_readable'] != 2:
            raise SystemExit('FAIL: readable graph does not contain both source lines')
        print('PASS: readable graph contains both source lines')


if __name__ == '__main__':
    main()
