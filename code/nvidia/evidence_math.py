"""Reproduce every planning arithmetic example in Chapter 36 (no GPU)."""
import json
from pathlib import Path
import statistics
root = Path(__file__).resolve().parents[2]
print('effective_sequences = 8 * 4 * 2 =', 8 * 4 * 2)
print('tokens_per_step = 8 * 4 * 2 * 64 =', 8 * 4 * 2 * 64)
print('target_accum = 4096 // (8 * 64) =', 4096 // (8 * 64))
print('training_state_GB = 7e9 * 16 / 1e9 =', 7e9 * 16 / 1e9)
print('state_per_rank_GB at world4 =', 7e9 * 16 / 1e9 / 4)
for machine, hourly in [('2xA100-80GB',3.24),('4xL40S',4.22),('2xH100',10.06)]:
    print(f'{machine}: expected 20 min compute cost ${hourly*20/60:.3f}; 5 min extra ${hourly*5/60:.3f}')
print('expected scaling example: R1=100000 R4=320000 speedup=',320000/100000,
      'efficiency=',320000/(4*100000))
def seed_losses(run_area=root / 'runs/36', seeds=(0, 1, 2)):
    """Best validation loss of each baseline seed run, or None when a run has no record.

    done.json holds it (Spark only). A clone has only the tracked metrics.jsonl, and the
    best loss is the minimum val_loss recorded there: the runner keeps the minimum.
    """
    vals = []
    for s in seeds:
        done, metrics = (run_area / f'seed-{s}' / name for name in ('done.json', 'metrics.jsonl'))
        if done.exists():
            vals.append(json.loads(done.read_text())['best_val'])
        elif metrics.exists() and metrics.read_text().strip():
            vals.append(min(json.loads(line)['val_loss'] for line in metrics.read_text().splitlines() if line.strip()))
        else:
            return None
    return vals


vals = seed_losses()
if vals:
    print('seed validation losses:', ', '.join(f'{v:.4f}' for v in vals))
    print(f'mean={statistics.mean(vals):.4f} sample_std={statistics.stdev(vals):.4f}')
