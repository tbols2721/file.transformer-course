"""All chapter arithmetic and statistical tables, recomputed from saved rows.

Reads saved reports from --runs (default: the author's runs/58); writes
<out>/statistics.json (default work/chapters/ch58).
"""
import argparse
import json
import math
from statistics import NormalDist
from harness import ROOT,atomic_json,io_args,parse_io
from bootstrap_ci import bootstrap_ci,paired_ci,wilson_ci


def exact_sign(wins,losses):
    n=wins+losses
    if n==0: return 1.0
    return min(1.,2*sum(math.comb(n,k) for k in range(min(wins,losses)+1))/2**n)


def holm(pvalues):
    order=sorted(range(len(pvalues)),key=pvalues.__getitem__); result=[0.]*len(order); previous=0.
    for rank,index in enumerate(order):
        previous=max(previous,min(1.,(len(order)-rank)*pvalues[index])); result[index]=previous
    return result


def main():
    args=parse_io(io_args(argparse.ArgumentParser(description=__doc__),runs=True)); R=args.runs
    output={}; table=[]; paired={}
    for task in ['arithmetic','instructions','papers']:
        reports={label:json.loads((R/f'{label}/{task}/report.json').read_text()) for label in ['qwen25','qwen3']}
        vectors={k:[x['score'] for x in v['rows']] for k,v in reports.items()}
        for label,report in reports.items():
            x=vectors[label]; n=len(x); p=sum(x)/n; low,high=wilson_ci(sum(x),n)
            table.append({'model':label,'task':task,'n':n,'successes':int(sum(x)),'accuracy':p,'se':math.sqrt(p*(1-p)/n),
                          'bootstrap':bootstrap_ci(x),'wilson':[low,high],'group_ci':report['group_mean_ci'],
                          'truncated':report['truncated']})
        a,b=vectors['qwen3'],vectors['qwen25']
        assert [x['id'] for x in reports['qwen3']['rows']]==[x['id'] for x in reports['qwen25']['rows']]
        wins=sum(x>y for x,y in zip(a,b)); losses=sum(x<y for x,y in zip(a,b)); n=len(a)
        paired[task]={'wins':wins,'losses':losses,'ties':n-wins-losses,'delta':(wins-losses)/n,
                      'paired_bootstrap':paired_ci(a,b),'exact_sign_p':exact_sign(wins,losses),
                      'mcnemar_uncorrected':(wins-losses)**2/(wins+losses) if wins+losses else 0}
    z=NormalDist().inv_cdf(.975); power_z=NormalDist().inv_cdf(.8); gap=.05; p0=.5; p1=.55; bar=(p0+p1)/2
    independent=math.ceil((z*math.sqrt(2*bar*(1-bar))+power_z*math.sqrt(p0*(1-p0)+p1*(1-p1)))**2/gap**2)
    discordance=.3
    paired_n=math.ceil((z*math.sqrt(discordance)+power_z*math.sqrt(discordance-gap**2))**2/gap**2)
    pvalues=[.001,.004,.009,.015,.024,.04,.06,.12,.3,.8]
    worked={'se_examples':[{'n':n,'p':.5,'se':math.sqrt(.25/n),'half_width':z*math.sqrt(.25/n)} for n in [100,400,1600]],
            'wilson_zero_of_20':wilson_ci(0,20),'bootstrap_zero_of_20':bootstrap_ci([0]*20),
            'toy_scores':[1,1,0,0],'toy_bootstrap':bootstrap_ci([1,1,0,0]),
            'toy_resamples':{'all_success':[1,1,1,1],'mixed':[1,1,0,0],'all_failure':[0,0,0,0]},
            'ten_independent_nulls_any_false_positive':1-.95**10,'bonferroni_threshold':.05/10,
            'example_pvalues':pvalues,'holm_adjusted':holm(pvalues),'independent_power_items_per_model':independent,
            'paired_power_discordance_assumption':discordance,'paired_power_items':paired_n,
            'z_975':z,'z_80':power_z,'gap':gap,'power':.8,'sign_toy_8_to_2':exact_sign(8,2),
            'tolerance_error':abs(1.000001-1),'tolerance_threshold':1e-6+1e-5,
            'set_f1_example':2*1/(2+2),'length_three_of_four_constraints':3/4,
            'scratchpad_example':{'a':27,'b':18,'c':3,'sum':27+18,'product':(27+18)*3}}
    output.update(table=table,paired=paired,worked=worked)
    if (R/'formats.json').exists():
        formats=json.loads((R/'formats.json').read_text())['rows']
        output['formats']={k:bootstrap_ci([x[k] for x in formats]) for k in ['free_generation_score','mc_generation_score','logprob_score']}
    if (R/'judge.json').exists():
        rows=json.loads((R/'judge.json').read_text())['rows']; valid=[r for r in rows if r['judge_score'] is not None]
        tp=sum(r['judge_score']==r['programmatic_gold']==1 for r in valid)
        tn=sum(r['judge_score']==r['programmatic_gold']==0 for r in valid)
        fp=sum(r['judge_score']==1 and r['programmatic_gold']==0 for r in valid)
        fn=sum(r['judge_score']==0 and r['programmatic_gold']==1 for r in valid)
        n=len(valid); observed=(tp+tn)/n; expected=((tp+fp)*(tp+fn)+(tn+fn)*(tn+fp))/n**2
        output['judge']={'valid':n,'invalid':len(rows)-n,'TP':tp,'TN':tn,'FP':fp,'FN':fn,'agreement':observed,
                         'chance_agreement':expected,'kappa':(observed-expected)/(1-expected) if expected<1 else None,
                         'agreement_ci':bootstrap_ci([float(r['judge_score']==r['programmatic_gold']) for r in valid])}
    if (R/'sampling/60/report.json').exists():
        sampled=[json.loads((R/f'sampling/{s}/report.json').read_text()) for s in [58,59,60]]
        rates=[x['accuracy']['mean'] for x in sampled]; mean=sum(rates)/len(rates)
        output['sampling']={'seeds':[58,59,60],'accuracies':rates,'mean':mean,'sample_sd':math.sqrt(sum((x-mean)**2 for x in rates)/(len(rates)-1)),'n_items':20}
    arithmetic_rows=json.loads((R/'qwen3/arithmetic/report.json').read_text())['rows']
    output['difficulty']={op:bootstrap_ci([x['score'] for x in arithmetic_rows if x['metadata']['operation']==op]) for op in ['add','subtract','multiply','two_step']}
    atomic_json(args.out/'statistics.json',output)
    for row in table: print(f"{row['model']} {row['task']} {row['successes']}/{row['n']}={row['accuracy']:.4f} bootstrap=[{row['bootstrap']['low']:.4f},{row['bootstrap']['high']:.4f}] Wilson=[{row['wilson'][0]:.4f},{row['wilson'][1]:.4f}]")
    print('paired',json.dumps(paired,sort_keys=True)); print('worked',json.dumps(worked,sort_keys=True))
    for k in ['formats','judge','sampling','difficulty']:
        if k in output: print(k,json.dumps(output[k],sort_keys=True))
if __name__=='__main__': main()
