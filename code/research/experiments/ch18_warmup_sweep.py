"""Paired post-LN training intervention reusing Chapter 18's train_run."""
import contextlib
import io
import math
import time
import numpy as np
import torch
from rt2_common import definitions, module, finish
SOURCES = ['12_optimization_experiments.py','02_train_reverse_task.py','transformer.py']


def run(smoke=False):
    """Constant aggressive rate versus warmup at a fixed update/data budget."""
    tr = module('transformer.py')
    rev = module('02_train_reverse_task.py')
    ns = dict(torch=torch,np=np,math=math,time=time,Transformer=tr.Transformer,
              TransformerConfig=tr.TransformerConfig,label_smoothed_loss=tr.label_smoothed_loss,
              greedy_decode=tr.greedy_decode)
    chapter = definitions(SOURCES[0], ['train_run','lr_schedule'],ns)
    rows = []
    for seed in ([0] if smoke else [0,1,2]):
        for warmup in (0,100):
            with contextlib.redirect_stdout(io.StringIO()):
                out = chapter.train_run(rev,'paired',pre_norm=False,peak=.01,warmup=warmup,
                            cosine=False,steps=2 if smoke else 300,n_layers=2,batch=32,seed=seed)
            rows.append(dict(seed=seed,warmup=warmup,steps=len(out['losses']),
                             final50_nats=out['final'],exact_match=out['exact'],max_grad=float(max(out['gnorms']))))
            assert np.isfinite(out['losses']).all() and 0 <= out['exact'] <= 1
    return rows


def main(argv=None):
    return finish(18, run, SOURCES, argv)

if __name__ == '__main__':
    main()
