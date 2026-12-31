"""GPU visibility and live host facts; launch only under flock and timeout."""
import os,platform,subprocess,torch
print('host',platform.node(),'architecture',platform.machine(),'pid',os.getpid())
print('torch',torch.__version__,'runtime',torch.version.cuda,'CUDA available',torch.cuda.is_available())
if torch.cuda.is_available():
    p=torch.cuda.get_device_properties(0)
    print('device',p.name,'capability',p.major,p.minor,'memory_GiB',round(p.total_memory/2**30,3))
print(subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip() or 'no GPU compute processes')
