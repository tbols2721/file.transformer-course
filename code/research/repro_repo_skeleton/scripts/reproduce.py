"""Reproduce Chapter 49 using an explicit, existing tutorial checkout; no installs."""
import argparse
from pathlib import Path
import subprocess
import sys

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tutorial-root',type=Path,required=True)
    p.add_argument('--runs',type=Path,default=Path('runs/49/public-grid'))
    p.add_argument('--figure',type=Path,default=Path('runs/49/public-frontier.png'))
    p.add_argument('--analyze-only',action='store_true',help='CPU-only: consume existing result JSON')
    a=p.parse_args(); root=a.tutorial_root.resolve()
    if not (root/'code/lab_gpt/my_gpt.py').is_file(): p.error('tutorial root lacks lab GPT dependency')
    python=root/'.venv/bin/python'
    runs=a.runs if a.runs.is_absolute() else root/a.runs
    figure=a.figure if a.figure.is_absolute() else root/a.figure
    if not a.analyze_only:
        subprocess.run([str(python),str(root/'code/research/scaling49.py'),'prepare'],cwd=root,check=True)
        subprocess.run([str(python),str(root/'code/research/run_scaling49.py'),'--out',str(runs)],cwd=root,check=True)
    subprocess.run([str(python),str(root/'code/research/scaling49.py'),'analyze','--runs',str(runs),'--figure',str(figure)],cwd=root,check=True)
if __name__=='__main__': main()
