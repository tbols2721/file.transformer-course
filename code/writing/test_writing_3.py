"""CPU fixtures for Part 3: seeded defects and an isolated fresh-reader gate."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import pytest
import figure_check as fc
import submission_check as sc


def test_bib_nested_and_defects(tmp_path):
    p = tmp_path/'r.bib'
    p.write_text('@article{a, author={A, B}, title={A {Nested} title}, year={2020}, journal={J}}')
    assert sc.check_bib(p) == []
    p.write_text('@article{a,title={X},year={bad}}')
    defects = '\n'.join(sc.check_bib(p))
    assert 'author' in defects and 'journal' in defects and 'four digits' in defects
    p.write_text('@article{broken, title={not closed}')
    assert 'unterminated' in '\n'.join(sc.check_bib(p))


def test_static_never_executes(tmp_path):
    p = tmp_path/'bad.py'
    p.write_text("raise RuntimeError('must not execute')\nplt.imshow(x, cmap='jet')\n")
    result = fc.audit_script(p)
    assert any('xlabel' in x for x in result['issues'])
    assert any('rainbow' in x for x in result['issues'])


def test_live_and_saved_defects(tmp_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(1, 1))
    ax.plot([0, 1], [0, 1])
    ax.plot([0, 1], [1, 0])
    ax.tick_params(labelsize=5)
    issues = '\n'.join(fc.metadata_issues(fc.audit_live(fig)))
    for term in ('xlabel', 'ylabel', 'font', 'legend', 'inches'):
        assert term in issues
    p = tmp_path/'low.png'
    fig.savefig(p, dpi=72)
    assert any('DPI' in s for s in fc.audit_saved(p)['issues'])
    fc.save_figure(fig, tmp_path/'meta')
    p = tmp_path/'meta.png'
    p.write_bytes(p.read_bytes() + b'changed')
    assert any('stale' in s for s in fc.audit_saved(p)['issues'])
    plt.close(fig)
    p = tmp_path/'fake.pdf'
    p.write_text('not a PDF')
    assert fc.audit_saved(p)['issues']


@pytest.mark.parametrize('name', ['runs/job/report.md', 'runs/research/reference/report.md', 'runs/research/reference/writing/a'])
def test_protected_output(name):
    with pytest.raises(ValueError):
        fc.safe_out(name)


def test_symlink_protection(tmp_path):
    target = tmp_path/'runs/research/reference'
    target.mkdir(parents=True)
    alias = tmp_path/'alias'
    alias.symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError):
        fc.safe_out(alias/'report.md')


def write_fixture(directory):
    from PIL import Image
    directory.mkdir(parents=True, exist_ok=True)
    for name in ('a', 'b'):
        Image.new('RGB', (900, 600), 'white').save(directory/f'{name}.png', dpi=(300, 300))
    draft = directory/'draft.md'
    draft.write_text('# Fixture manuscript\n\n' +
        'This constructed fixture checks packaging only. It makes no empirical research claim. '*12 +
        '\n![First diagnostic](a.png)\n![Second diagnostic](b.png)\n## Checklist\n'
        'The figures are fixtures and the source is a citation parsing example.\n')
    (directory/'refs.bib').write_text('@misc{x,author={Example, A},title={Fixture},year={2026}}')
    return draft


def test_gate_and_anonymization(tmp_path):
    d = tmp_path/'work/writing/submission'
    assert sc.check(None, gate=True, directory=d)[0]
    draft = write_fixture(d)
    assert sc.check(None, gate=True, directory=d)[0] == []
    draft.write_text(draft.read_text() + '\n## Acknowledgements\nThanks to Example University. '
                     'Our previous work https://github.com/testauthor/project. Dr Fixture.\n')
    issues = '\n'.join(sc.check(draft, identities=['Dr Fixture'], gate=True, directory=d)[0])
    for term in ('acknowledgements', 'identity', 'configured identity'):
        assert term in issues
    assert sc.check(draft, anonymous=False, gate=True, directory=d)[0] == []
    (d/'b.png').unlink()
    assert any('missing figure' in s for s in sc.check(draft, anonymous=False)[0])


def test_pdf_page_count(tmp_path):
    if not shutil.which('pdfinfo'):
        pytest.skip('pdfinfo not installed')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    draft = write_fixture(tmp_path/'submission')
    pdf = tmp_path/'two.pdf'
    with PdfPages(pdf) as pp:
        fig = plt.figure()
        pp.savefig(fig)
        pp.savefig(fig)
        plt.close(fig)
    issues, notes = sc.check(draft, pdf=pdf, max_pages=1)
    assert any('exceeds' in s for s in issues)
    assert any('total pages: 2' in s for s in notes)


def test_demo_headless(tmp_path):
    fc.demo(tmp_path/'figures', root=tmp_path)  # constructed fallback for clean clone
    assert len(list((tmp_path/'figures').glob('*.png'))) == 12
    assert len(list((tmp_path/'figures').glob('*.pdf'))) == 12
    for p in (tmp_path/'figures').glob('*fixed.png'):
        assert fc.audit_saved(p)['issues'] == []


def test_cli_fresh_copy(tmp_path):
    script_dir = tmp_path/'code/writing'
    script_dir.mkdir(parents=True)
    for source in ('submission_check.py', 'figure_check.py'):
        shutil.copy(Path(__file__).parent/source, script_dir/source)
    cmd = [sys.executable, 'code/writing/submission_check.py', '--check']
    fail = subprocess.run(cmd, cwd=tmp_path, text=True, capture_output=True)
    assert fail.returncode == 1
    write_fixture(tmp_path/'work/writing/submission')
    passed = subprocess.run(cmd, cwd=tmp_path, text=True, capture_output=True)
    assert passed.returncode == 0, passed.stdout + passed.stderr
    refused = subprocess.run(cmd + ['--out', 'runs/research/reference/no.md'],
                             cwd=tmp_path, text=True, capture_output=True)
    assert refused.returncode == 2
