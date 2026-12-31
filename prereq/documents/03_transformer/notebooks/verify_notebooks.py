"""Check exact visible/source reuse, local links, kernels and retained execution."""
import ast
import hashlib
import json
from pathlib import Path
import re
import sys
import nbformat
from execute_notebooks import source_digest,digest

HERE=Path(__file__).resolve().parent


def functions(source):
    return {node.name:ast.dump(node,include_attributes=False) for node in ast.parse(source).body if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef))}


def verify():
    notebooks=sorted(HERE.glob('[0-9][0-9]_*.ipynb'))
    assert len(notebooks)==12
    assert [path.name[:2] for path in notebooks]==[f'{i:02}' for i in range(12)]
    support={}
    for name in ['reference.py','backward.py','training.py','decoding.py']:
        support.update(functions((HERE/name).read_text()))
    exports=[];links=0;code=0;cells=0
    for path in notebooks:
        notebook=nbformat.read(path,as_version=4);nbformat.validate(notebook)
        assert notebook.metadata.kernelspec.name=='transformer-reconstruction',path.name
        # Later notebooks additionally fail early if manually opened in a
        # different environment. All twelve require the named learner kernel
        # above and actual recorded runtime-prefix checks below.
        if int(path.name[:2])>=6:
            assert any('sys.prefix' in c.source and '.venv' in c.source for c in notebook.cells if c.cell_type=='code'),path.name
        for cell in notebook.cells:
            cells+=1
            if cell.cell_type=='markdown':
                for target in re.findall(r'\]\(([^)]+)\)',cell.source):
                    if '://' in target or target.startswith('#'):continue
                    assert (path.parent/target.split('#')[0]).exists(),(path.name,cell.id,target)
                    links+=1
            elif cell.cell_type=='code':
                ast.parse(cell.source);code+=1
                own=functions(cell.source)
                for export in cell.metadata.get('exports',[]):
                    assert export in own and export in support,(path.name,cell.id,export)
                    assert own[export]==support[export],(path.name,cell.id,export,'support differs from taught AST')
                    exports.append(dict(notebook=path.name,cell_id=cell.id,exports=cell.metadata.exports,source_sha256=hashlib.sha256(cell.source.encode()).hexdigest()))
    # First-half generated source has a frozen cell-hash inventory.
    first=json.loads((HERE/'reference_provenance.json').read_text())
    for row in first:
        notebook=nbformat.read(HERE/row['notebook'],as_version=4)
        cell=next(c for c in notebook.cells if c.id==row['cell_id'])
        assert hashlib.sha256(cell.source.encode()).hexdigest()==row['source_sha256']
    records=sorted(HERE.glob('*kernel_execution.json'))
    coverage={};prefix_coverage=set()
    for record in records:
        evidence=json.loads(record.read_text());assert evidence['passed']
        for row in evidence['notebooks']:
            notebook=nbformat.read(HERE/row['notebook'],as_version=4)
            actual_code=[c for c in notebook.cells if c.cell_type=='code' and c.source.strip()]
            assert row['code_cells']==len(actual_code)==len(row['cells'])
            assert [c.id for c in actual_code]==[c['id'] for c in row['cells']]
            current=source_digest(notebook)
            assert current==row.get('current_editorial_source_sha256',row['source_sha256']),(record.name,row['notebook'],'source drift')
            if current!=row['source_sha256']:
                assert 'only Markdown' in row['editorial_refresh']
                # Do not relabel an old execution: require a separate actual
                # fresh execution of the final current teaching source.
                assert any(other['source_sha256']==current and other['notebook']==row['notebook']
                           for other_record in records
                           for other in json.loads(other_record.read_text())['notebooks'])
            kernel=row['kernel']
            assert kernel['python']=='3.14.8' and kernel['numpy']=='2.5.3'
            if 'prefix' in kernel:
                assert Path(kernel['prefix']).resolve()==(HERE/'.venv').resolve()
                prefix_coverage.add(row['notebook'])
            else:
                # Preserve the initial receipts, which recorded executable and
                # versions before the probe also recorded sys.prefix. A new
                # actual execution must supply that missing field below.
                assert record.name in {'first_half_kernel_execution.json',
                    'first_half_root_kernel_execution.json','first_half_external_kernel_execution.json'}
                assert int(row['notebook'][:2])<6
            assert Path(kernel['executable']).absolute()==HERE/'.venv/bin/python'
            if row['wrote_canonical_outputs']:
                expected={r['id']:r for r in row['cells']}
                for cell in notebook.cells:
                    if cell.cell_type=='code' and cell.source.strip():
                        assert cell.execution_count==expected[cell.id]['execution_count']
                        assert digest(cell.outputs)==expected[cell.id]['output_sha256'],(row['notebook'],cell.id,'output drift')
            coverage.setdefault(row['notebook'],set()).add(row['kernel_cwd'])
    expected_cwds={str(HERE),str(HERE.parents[2]),'/tmp'}
    for path in notebooks:
        assert expected_cwds<=coverage.get(path.name,set()),(path.name,coverage.get(path.name))
        assert path.name in prefix_coverage,(path.name,'missing actual runtime-prefix evidence')
    spec=HERE/'.venv/share/jupyter/kernels/transformer-reconstruction/kernel.json'
    kernel=json.loads(spec.read_text())
    assert Path(kernel['argv'][0]).absolute()==HERE/'.venv/bin/python'
    launcher=json.loads((HERE/'learner_launcher_verification.json').read_text())
    assert launcher['passed'] and launcher['selected_kernel']=='transformer-reconstruction'
    assert launcher['server_root']==str(HERE.parents[2])
    assert Path(launcher['actual_kernel']['prefix']).resolve()==HERE/'.venv'
    assert hashlib.sha256((HERE/'launch_notebooks.py').read_bytes()).hexdigest()==launcher['source_sha256']['launch_notebooks.py']
    demo=json.loads((HERE/'demo_results.json').read_text())
    preflight=json.loads((HERE/'demo_preflight.json').read_text())
    assert demo['source_sha256']==preflight['source_sha256']
    for name,expected in demo['source_sha256'].items():
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==expected,('frozen demo source drift',name)
    paper=json.loads((HERE.parent/'results.json').read_text())
    for name,expected in paper['source_hashes'].items():
        path=HERE.parent/name if name!='adam.py' else HERE.parent.parent/'02_adam/adam.py'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==expected,('accepted paper source drift',name)
    material=notebooks + sorted(HERE.glob('*.py')) + sorted(HERE.glob('*.md')) + [HERE/name for name in
        ['pyproject.toml','uv.lock','reference_provenance.json',
         'demo_preflight.json','demo_results.json','learner_launcher_verification.json']]
    material += sorted((HERE/'demo_execution_history').rglob('*.md'))
    material += sorted(p for p in (HERE/'review').glob('*') if p.suffix in {'.py','.json','.md'})
    return dict(schema='transformer_reconstruction_notebook_verification_v1',
                passed=True,notebooks=len(notebooks),cells=cells,code_cells=code,local_notebook_links=links,
                visible_export_definitions=len(exports),fresh_kernel_cwds=sorted(expected_cwds),execution_records=[p.name for p in records],
                actual_prefix_verified_notebooks=sorted(prefix_coverage),
                source_sha256={str(p.relative_to(HERE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in material},
                execution_record_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in records},
                frozen_paper_results_sha256=hashlib.sha256((HERE.parent/'results.json').read_bytes()).hexdigest(),
                frozen_demo_source_hashes_match=True,
                actual_learner_launcher_verified=True,
                learner_kernel='transformer-reconstruction',python=sys.version.split()[0],numpy=__import__('numpy').__version__,
                interpretation='Fresh kernels and checks verify execution/mechanisms; default capstone attempt remains explicitly unattempted; no mastery or original-width training claim')


if __name__=='__main__':
    result=verify();print(json.dumps(result,indent=2,allow_nan=False))
    if '--write' in sys.argv:
        (HERE/'notebook_verification.json').write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
