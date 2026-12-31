"""Price arithmetic only; never provisions anything. Rates fetched 2026-10-06."""
from pathlib import Path
import json
RATES = [
 ('Lambda 1x H100 SXM',4.29,'https://lambda.ai/pricing'),
 ('Runpod H100 SXM',3.49,'https://www.runpod.io/pricing'),
 ('DigitalOcean 1x HGX H100',4.41,'https://www.digitalocean.com/pricing/gpu-droplets'),
 ('CoreWeave Classic HGX H100 + 16 vCPU + 64 GB RAM',4.76+16*.01+64*.005,'https://www.coreweave.com/pricing/classic')]
def estimate(rate, seconds_per_step=.143, steps=100000, overhead_hours=.9):
 return steps*seconds_per_step/3600, (steps*seconds_per_step/3600+overhead_hours)*rate
DEFAULT_OUT='work/day0/p0i/costs.json'  # the reader's folder; runs/day0/p0i holds the author's record
def main(out=DEFAULT_OUT):
 rows=[]
 for name,rate,url in RATES:
  hours,total=estimate(rate)
  print(f'{name}: rate=${rate:.2f}/h training_h={hours:.3f} training_cost=${hours*rate:.2f} plus_0.9h=${total:.2f}')
  rows.append(dict(provider=name,rate=rate,training_hours=hours,total_cost=total,url=url,assumption='H100 historical .143 s/update reused; unverified on these providers'))
 out=Path(out)
 out.parent.mkdir(parents=True,exist_ok=True)
 out.write_text(json.dumps(rows,indent=2)+'\n')
 return out
if __name__=='__main__':
 import sys
 main(*sys.argv[1:2])
