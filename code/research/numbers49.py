"""Print the chapter's derived arithmetic from saved measured results; CPU only.

The split sizes come from the data manifest of the reference run. runs/49/data/manifest.json is not
tracked (the data folder is refilled by `scaling49.py prepare`), so on a clone the script reads the
same JSON from the tracked runs/49/prepare.log, which is what `prepare` printed in that run.
"""
import argparse
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
MANIFESTS=('runs/49/data/manifest.json','runs/49/prepare.log')
RESTORE='OMP_NUM_THREADS=4 .venv/bin/python code/research/scaling49.py prepare --out runs/49/data'


def load_manifest(path=None,root=ROOT):
    """The manifest dict and the path it came from; exits with the restore command when none exists."""
    candidates=[Path(path)] if path else [Path(root)/name for name in MANIFESTS]
    for candidate in candidates:
        if candidate.is_file():
            return json.loads(candidate.read_text()),candidate
    raise SystemExit('numbers49: no data manifest found (looked for '+', '.join(str(c) for c in candidates)+').\n'
                     f'Restore it with: {RESTORE}')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,help='manifest JSON (default: runs/49/data/manifest.json, else runs/49/prepare.log)')
    args=parser.parse_args(argv)
    root=ROOT
    rows=[json.loads(p.read_text()) for p in (root/'runs/49/grid').glob('*/result.json')]
    m,_=load_manifest(args.manifest)
    train=sum(x['train'] for x in m['counts']); val=sum(x['val'] for x in m['counts'])
    print(f'train_bytes={train} validation_bytes={val} eval_presentations={16*8*128}')
    print(f'largest_token_budget_per_train_byte={524288/train:.6f}')
    print(f'launcher_wall_seconds={sum(x["wall_seconds_including_lock_wait"] for x in json.loads((root/"runs/49/grid/jobs.json").read_text())):.6f}')
    for size in ['s','m','l','xl']:
        a=next(x for x in rows if x['size']==size and x['steps']==32)
        b=next(x for x in rows if x['size']==size and x['steps']==512)
        print(f'{size}: loss_decrease={a["val_loss"]-b["val_loss"]:.6f}')
    print(f'near_iso_compute_ratio={(6*771200*131072)/(6*3016960*32768):.6f}')
    print(f'largest_vs_medium_compute_ratio={23339520/3016960:.6f}')
    print(f'4x_compute_balanced_example_N_factor={4**.5} D_factor={4**.5}')
    print(f'30M_target_compute={6*30_000_000*600_000_000}')


if __name__=='__main__': main()
