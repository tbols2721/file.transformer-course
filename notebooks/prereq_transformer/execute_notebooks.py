# Provenance: OpenAI Astra and Sol-6.1, ~/file.oai, DGX Spark, 2026-10-03..06.
# Adapted only repository-root depth and OMP thread limit for this integration.
"""Run real fresh IPython kernels; record original cells, outputs, and kernel runtime."""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import nbformat
from nbclient import NotebookClient
from jupyter_client import AsyncKernelManager
from jupyter_client.kernelspec import KernelSpecManager

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def source_digest(notebook):
    return digest([dict(type=c.cell_type, id=c.get('id'), source=c.source,
                        exports=c.metadata.get('exports', [])) for c in notebook.cells])


async def execute_one(path, cwd, write=False):
    notebook = nbformat.read(path, as_version=4)
    original_source = source_digest(notebook)
    expected = str(Path(sys.executable).absolute())
    expected_prefix = str(Path(sys.prefix).resolve())
    # This diagnostic cell changes no lesson state and is removed from saved notebooks.
    probe = nbformat.v4.new_code_cell(
        'import sys as _qa_sys, json as _qa_json, numpy as _qa_numpy\n'
        f'assert _qa_sys.executable == {expected!r}, _qa_sys.executable\n'
        f'assert _qa_sys.prefix == {expected_prefix!r}, _qa_sys.prefix\n'
        'assert _qa_numpy.__version__ == "2.5.3"\n'
        'print("KERNEL_RUNTIME=" + _qa_json.dumps({"executable": _qa_sys.executable, "prefix": _qa_sys.prefix, '
        '"python": _qa_sys.version.split()[0], "numpy": _qa_numpy.__version__}))',
        id='verification-runtime')
    notebook.cells.insert(0, probe)
    with tempfile.TemporaryDirectory(prefix='transformer-notebook-kernel-') as directory:
        temporary = Path(directory)
        spec = temporary / 'specs' / 'transformer-local'
        spec.mkdir(parents=True)
        runtime = temporary / 'runtime'
        runtime.mkdir()
        environment = dict(IPYTHONDIR=str(temporary / 'ipython'), MPLCONFIGDIR=str(temporary / 'mpl'),
                           JUPYTER_RUNTIME_DIR=str(runtime), OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='4',
                           TRANSFORMER_NOTEBOOK_DIR=str(HERE))
        (spec / 'kernel.json').write_text(json.dumps(dict(
            argv=[expected, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
            display_name='Transformer reconstruction (temporary QA)', language='python', env=environment)))
        manager = AsyncKernelManager(kernel_name='transformer-local',
                                     kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(spec.parent)]),
                                     transport='ipc', ip=str(runtime / 'kernel'))
        client = NotebookClient(notebook, km=manager, timeout=120,
                                resources={'metadata': {'path': str(cwd)}})
        try:
            await client.async_execute()
        finally:
            if manager.has_kernel:
                await manager.shutdown_kernel(now=True)
        text = ''.join(o.get('text', '') for o in probe.outputs)
        line = next(line for line in text.splitlines() if line.startswith('KERNEL_RUNTIME='))
        kernel = json.loads(line.split('=', 1)[1])
    notebook.cells.pop(0)
    records = []
    for cell in notebook.cells:
        if cell.cell_type != 'code' or not cell.source.strip():
            continue
        if cell.execution_count is None or any(o.output_type == 'error' for o in cell.outputs):
            raise AssertionError('unexecuted/error code cell: ' + cell.id)
        records.append(dict(id=cell.id, execution_count=cell.execution_count,
                            output_count=len(cell.outputs), output_sha256=digest(cell.outputs),
                            stdout=''.join(o.get('text', '') for o in cell.outputs)[:1000]))
    if source_digest(notebook) != original_source:
        raise AssertionError('execution changed teaching source')
    if write:
        nbformat.write(notebook, path)
    return dict(notebook=path.name, kernel_cwd=str(cwd), kernel=kernel,
                source_sha256=original_source, code_cells=len(records), cells=records,
                wrote_canonical_outputs=write, passed=True)


async def run(args):
    paths = [HERE / name for name in args.notebooks] if args.notebooks else sorted(HERE.glob('[0-9][0-9]_*.ipynb'))
    cwd = HERE if args.cwd == 'notebook' else ROOT if args.cwd == 'root' else Path(args.cwd).resolve()
    observations = []
    for path in paths:
        row = await execute_one(path, cwd, args.write)
        observations.append(row)
        print(f"PASS: {path.name}: {row['code_cells']} code cells, actual kernel {row['kernel']['python']}/{row['kernel']['numpy']}")
    evidence = dict(schema='transformer_notebook_kernel_verification_v1', passed=True,
                    notebooks=observations, count=len(observations),
                    interpretation='Fresh real IPython kernel per notebook; fixture/solution assertions execute in original cells')
    if args.record:
        Path(args.record).write_text(json.dumps(evidence, indent=2, sort_keys=True, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('notebooks', nargs='*', help='Owned notebook filenames; default all numbered notebooks')
    parser.add_argument('--cwd', default='notebook', help='notebook, root, or explicit working directory')
    parser.add_argument('--write', action='store_true', help='Explicitly retain successful outputs in owned canonical notebooks')
    parser.add_argument('--record', help='Explicit JSON verification output path')
    asyncio.run(run(parser.parse_args()))
