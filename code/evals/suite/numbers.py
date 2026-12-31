"""Executable arithmetic for every new statistical worked example in Chapter 62."""
import json
import math
import numpy as np
from eval.bootstrap_ci import bootstrap_ci


def main():
    scores=[1,1,1,0]; delta=[0,0,-1,0]
    output=dict(uniform_loss=math.log(16), uniform_probability=1/16,
        variance_two_passes=float(np.var([2,4],ddof=0)),layernorm_variance=1.25/(1.25+1e-5),
        sample_accuracy=sum(scores)/len(scores),bernoulli_se=math.sqrt(.75*.25/4),
        accuracy_bootstrap=bootstrap_ci(scores,resamples=1000),
        paired_delta=bootstrap_ci(delta,resamples=1000),
        flake_upper_95=1-.05**(1/10),
        legal_windows_9_7_block3=(9-3)+(7-3),
        initialization_standard_error=.02/math.sqrt(512),
        scaled_residual_std=.02/math.sqrt(2*2),
        initial_gpt_gap=2.826921-math.log(16),
        clip_scale=1/7.168740,
        duplicates_fraction=41800/4508785,
        gpt_seed_loss_range=.003196-.002500,
        bootstrap_two_item_means=[0,.5,1])
    print(json.dumps(output,indent=2))

if __name__=='__main__': main()
