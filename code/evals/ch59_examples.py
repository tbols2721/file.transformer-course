"""Every small worked statistic in Chapter 59, reproducible on CPU."""
import argparse
import json
from ch59_metrics import retrieval_metrics,cohen,fleiss,pass_at_k
import ch59_run as R
from bootstrap_ci import wilson_ci,paired_ci

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='work/chapters/ch59',help='output directory (default: yours; runs/59 is the reference)')
    OUT=R.set_out(p.parse_args().out)
    result={
      'retrieval':retrieval_metrics(['irrelevant','paper_a','paper_b'],{'paper_a','paper_b'},3),
      'dcg':1/__import__('math').log2(3)+1/__import__('math').log2(4),
      'ideal_dcg':1+1/__import__('math').log2(3),
      'cohen_fixture':cohen(['A','A','B','B'],['A','B','B','B']),
      'fleiss_fixture':fleiss([[3,0],[2,1],[0,3],[1,2]]),
      'pass_fixture':{'n':10,'c':3,'k':2,'pass_at_k':pass_at_k(10,3,2),'naive':1-(1-3/10)**2},
      'safety_fixture':{'benign':20,'false_refusals':3,'over_refusal':3/20,'restricted':20,'appropriate_refusals':18,'refusal_rate':18/20,'balanced_accuracy':((20-3)/20+18/20)/2},
      'success_fixture':{'first_attempt':[True,False,False,True],'any_of_three':[True,True,False,True],'success_at_1':2/4,'success_at_3':3/4},
      'faithfulness_fixture':{'supported_claims':3,'claims':4,'faithfulness':3/4,'correct_facts':2,'required_facts':3,'fact_recall':2/3},
      'annotation_cost_fixture':{'items':50,'raters':3,'minutes_per_item':2,'hours':50*3*2/60,'assumed_hourly_rate':24,'assumed_cost':50*3*2/60*24},
      'wilson_zero_of_15':wilson_ci(0,15),
      'paired_fixture':paired_ci([1,1,0,0],[1,0,1,0]),
      'latency_fixture':{'seconds':[1,2,2,3,7],'mean':3.0,'nearest_rank_p95':7},
      'steps_fixture':{'minimum':2,'actual':3,'efficiency':2/3},
    }
    (OUT/'examples.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
