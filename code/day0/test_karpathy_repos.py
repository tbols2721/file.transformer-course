"""Offline contracts for the additive Karpathy repository and essay shelf."""
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote,urlsplit
import pytest
from course_assets import check_targets, refill_hint

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'courses/karpathy_repos'
SLUGS=('nanochat','llmc','mingpt','llm101n','arxiv_sanity_lite','convnetjs')
ESSAYS=('recipe','backprop','software_2','rnn','pong','imagenet','phd','hacker','linear','microgpt')
SPEC=importlib.util.spec_from_file_location('karpathy_manifest',ROOT/'paper/download_papers.py')
MOD=importlib.util.module_from_spec(SPEC);sys.modules[SPEC.name]=MOD;SPEC.loader.exec_module(MOD)


def local_links(path,absent=None):
    # Upstream raw files intentionally preserve original relative URLs; authored
    # navigation and the separately converted README are the offline interface.
    # Targets that are gitignored and absent go to ``absent`` (refillable); others fail.
    text=path.read_text()
    text=re.sub(r'```.*?```','',text,flags=re.S)
    text=re.sub(r'`[^`]*`','',text)
    pairs=[]
    for target in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)',text):
        parsed=urlsplit(target)
        if parsed.scheme or not parsed.path:continue
        if not (path.parent/unquote(parsed.path)).exists():
            pairs.append((f'{path.relative_to(ROOT)} -> {target}',path.parent/unquote(parsed.path)))
    if absent is None:
        check_targets(pairs,refill_hint(path.parent))
    else:
        absent.extend(pairs)


@pytest.mark.parametrize('slug',SLUGS)
def test_folder_contract(slug):
    d=BASE/slug
    absent=[]
    for name in ('README.md','MAP.md','fetch.sh'):
        assert (d/name).is_file()
    for name in ('README.md','MAP.md'):
        s=(d/name).read_text()
        assert '🔬 Do' in s and '📓 Act' in s
        assert f'work/courses/karpathy_repos/{slug}/log.md' in s
        assert 'critique_prompt.md' in s
        local_links(d/name,absent)
    s=(d/'README.md').read_text()
    assert 'Licence' in s
    assert re.search(r'`[a-f0-9]{40}`',s)
    if slug!='llm101n':assert (d/'LICENSE').is_file() and 'MIT' in s
    else:assert 'No licence stated' in s and 'does not yet exist' in s
    assert f']({slug}/README.md)' in (BASE/'README.md').read_text()
    subprocess.run(['bash','-n',str(d/'fetch.sh')],check=True,capture_output=True)
    for p in d.glob('*.md'):local_links(p,absent)
    for p in d.glob('notes/*.md'):
        if p.name!='upstream_README.md':local_links(p,absent)
    code=d/'code'
    if code.exists():
        assert not list(code.rglob('.git'))
        assert all(p.stat().st_size<=2_000_000 for p in code.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    check_targets(absent,refill_hint(d))


def test_companions_and_actual_run_receipts():
    for slug in ('nanochat','llmc','mingpt'):
        s=(BASE/slug/'companion.md').read_text()
        assert 'In this program' in s
        assert (BASE/slug/'exercises.md').is_file()
    assert (BASE/'nanochat/companion.md').read_text().strip()
    assert 'heldout_exact_sum=0/20' in (BASE/'mingpt/notes/cpu_adder_output.txt').read_text()
    receipt=json.loads((ROOT/'runs/karpathy2/llmc_full_cpu_receipt.json').read_text())
    assert receipt['exit_code']==0 and receipt['elapsed_seconds']<180
    log=(ROOT/'runs/karpathy2/llmc_full_cpu.log').read_text()
    assert len(re.findall(r'^step \d+:',log,re.M))==41
    assert 'generating:' in log


@pytest.mark.parametrize('slug',ESSAYS)
def test_essay_coverage(slug):
    entry=[p for p in MOD.MANIFEST if p.folder=='09_research_craft' and p.slug=='karpathy_'+slug]
    assert len(entry)==1
    p=entry[0]; name=f'karpathy_{slug}.md'
    assert p.url.startswith('https://') and not p.pdf # downloader fetches PDFs only; source is HTML
    assert f'explainer: {name}' in p.note
    text=(ROOT/'paper/explainers'/name).read_text()
    assert text.strip()
    assert 'Read this when you reach' in text
    assert f']({name})' in (ROOT/'paper/explainers/_index_09.md').read_text()
    catalog=json.loads((ROOT/'runs/karpathy2/essay_sources.json').read_text())
    row=next(c for c in catalog if c['slug']==slug)
    assert row['status'].startswith('pdf') or row['status']=='html-only'
    assert (ROOT/row['html_file']).is_file()
    local_links(ROOT/'paper/explainers'/name)


def test_index_checklist_and_manifest_cli():
    local_links(BASE/'README.md');local_links(BASE/'recipe_checklist.md')
    s=(ROOT/'paper/explainers/_index_09.md').read_text()
    assert "## Theme E — Karpathy's essays" in s
    section=s.split("## Theme E — Karpathy's essays\n\n",1)[1]
    assert section.split('\n\n')[1].strip()
    subprocess.run([sys.executable,str(ROOT/'paper/download_papers.py'),'--list'],check=True,capture_output=True,text=True)
