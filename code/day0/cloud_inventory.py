"""Local proofs supporting documentation-only cluster commands."""
from pathlib import Path
import os,platform,shutil,sys
from cloud_costs import estimate,RATES
checks=[
 lambda:platform.node(),lambda:platform.machine(),lambda:str(Path.cwd()),
 lambda:str(Path('runs').is_dir()),lambda:str(Path('.venv/bin/python').exists()),
 lambda:shutil.which('sbatch') or 'sbatch: not installed',lambda:shutil.which('srun') or 'srun: not installed',
 lambda:shutil.which('kubectl') or 'kubectl: not installed',lambda:shutil.which('aws') or 'aws: not installed',
 lambda:shutil.which('gcloud') or 'gcloud: not installed',lambda:os.environ.get('SLURM_JOB_ID','no Slurm allocation'),
 lambda:os.environ.get('CUDA_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES unset (not a GPU availability test)'),
 lambda:'\n'.join(x for x in Path('code/day0/slurm_job_template.sh').read_text().splitlines() if x.startswith('#SBATCH')),
 lambda:'\n'.join(x.strip() for x in Path('code/day0/k8s_job_template.yaml').read_text().splitlines() if 'nvidia.com/gpu' in x),
 lambda:'local outputs: '+str(Path('runs/day0/p0i').is_dir()),
 lambda:'multigpu log files: '+str(len(list(Path('runs/multigpu').glob('*.json')))),
 lambda:f'training_hours={estimate(1)[0]:.3f}',lambda:f'CoreWeave configured_rate={RATES[3][1]:.2f}',
 lambda:'template shell='+Path('code/day0/slurm_job_template.sh').read_text().splitlines()[0],
 lambda:'decision: CPU preparation here; no cloud provisioned'
]
if __name__=='__main__': print(checks[int(sys.argv[1])-1]())
