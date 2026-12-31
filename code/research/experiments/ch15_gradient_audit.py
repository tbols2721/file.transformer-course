"""Whole-model gradient audit across weight tying and seeds."""
import numpy as np
from rt2_common import module, finish
SOURCES = ['09_transformer_numpy_backprop.py']


def run(smoke=False):
    """Compare hand backprop with autograd, including a deliberately corrupted gradient."""
    nb = module(SOURCES[0])
    rows = []
    for seed in ([0] if smoke else [0,1,2]):
        for tied in (False,True):
            model = nb.DecoderOnlyTransformer(nb.VOCAB,16,4,2,32,nb.T_MAX,np.random.default_rng(seed),tie=tied)
            loss_error, grad_error = nb.compare_with_torch(model, verbose=False, seed=seed)
            key_grad = max(float(np.abs(g).max()) for n,p,g in model.named_parameters() if n.endswith('wk.b'))
            # Control: a fresh batch where every analytic gradient is doubled before comparison.
            x,y,_ = nb.make_dataset(np.random.default_rng(seed+10), 2)
            ce = nb.SoftmaxCrossEntropy(ignore_index=nb.PAD)
            ce.forward(model.forward(x),y); model.zero_grad(); model.backward(ce.backward())
            _,ref = nb.torch_reference(model,x,y,nb.PAD)
            corrupted = max(float(np.abs(2*g-ref[n]).max()) for n,p,g in model.named_parameters())
            rows.append(dict(seed=seed, tied=tied, loss_abs_error=loss_error, grad_max_error=grad_error,
                             key_bias_max=key_grad, doubled_grad_error=corrupted))
            assert loss_error < 1e-12 and grad_error < 1e-12 and corrupted > 1e-3
    return rows


def main(argv=None):
    return finish(15, run, SOURCES, argv)

if __name__ == '__main__':
    main()
