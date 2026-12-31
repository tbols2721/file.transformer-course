"""Run lesson preservation suites from source alone, with Git calls forbidden."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
SUITES=('code/math/test_change_to_gradient.py','code/math/test_arithmetic_steps.py',
        'code/nn/test_nn_nn1a.py')


def copy_preservation_sources(destination):
    """Explicit source/evidence allowlist excludes Git, assets and learner work."""
    files=('pytest.ini','TEACHING_DEPTH.md','code/math/arithmetic_steps.py',
           'code/math/change_to_gradient.py','code/math/test_change_to_gradient.py',
           'code/math/test_arithmetic_steps.py','code/math/test_preservation_portability.py',
           'code/math/fixtures/change_to_gradient_preservation.json',
           'code/nn/nn1a.py','code/nn/test_nn_nn1a.py','code/nn/fixtures/nn1a_navigation.json',
           'code/research/lesson.py','code/research/start.py',
           'code/research/research_log_template.md','code/research/notes_template.md',
           'code/research/critique_prompt.md','code/research/rubric.md',
           'prereq/lessons/01_foundations/001_learning_and_running_python.md',
           'prereq/lessons/01_foundations/002_numbers_and_place_value.md',
           'prereq/lessons/01_foundations/004_fractions.md',
           'runs/math/arithmetic_steps/examples_corrected_final.json',
           'runs/change_to_gradient_20261008/examples.json')
    for relative in files:
        target=destination/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/relative,target)
    # Arithmetic's local-link checks need the linked source chapters, never learner data.
    for source in (ROOT/'tutorial').glob('*.md'):
        target=destination/'tutorial'/source.name
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(source,target)
    # The lessons' header lines link their companion notebooks (tracked files, not learner data).
    for source in (ROOT/'notebooks').glob('nb00m_*.ipynb'):
        target=destination/'notebooks'/source.name
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(source,target)


def run_git_free_suites(destination):
    copy_preservation_sources(destination)
    assert not (destination/'.git').exists() and not (destination/'work').exists()
    (destination/'.venv/bin').mkdir(parents=True)
    (destination/'.venv/bin/python').symlink_to(sys.executable)
    tools=destination/'forbidden-git';tools.mkdir()
    marker=destination/'git-was-called'
    git=tools/'git'
    git.write_text('#!/bin/sh\nprintf "unexpected Git call\\n" >> "$PRESERVATION_GIT_MARKER"\nexit 91\n')
    git.chmod(0o700)
    env=dict(os.environ,OMP_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1',
             PRESERVATION_GIT_MARKER=str(marker),PATH=str(tools)+os.pathsep+os.environ.get('PATH',''))
    result=subprocess.run([sys.executable,'-B','-m','pytest',*SUITES,
                           'code/math/test_preservation_portability.py',
                           '-k','not test_suites_without_project_history','-q',
                           '-p','no:cacheprovider','--tb=short'],cwd=destination,
                          text=True,capture_output=True,env=env,timeout=120)
    assert result.returncode==0,result.stdout+result.stderr
    assert not marker.exists(), 'source-copy tests invoked Git'
    assert not (destination/'.git').exists()
    return result.stdout


def test_suites_without_project_history(tmp_path):
    run_git_free_suites(tmp_path/'source-mirror')
