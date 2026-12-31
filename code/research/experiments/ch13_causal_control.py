"""Turn the causal-mask exercise into a falsifiable intervention."""
import torch
from rt2_common import module, finish
SOURCES = ['transformer.py']


def run(smoke=False):
    """Perturb future values; compare prefix change with and without a causal mask."""
    chapter = module(SOURCES[0])
    rows = []
    for seed in ([0] if smoke else [0,1,2]):
        torch.manual_seed(seed)
        q,k,v = [torch.randn(1,1,6,4,dtype=torch.float64) for _ in range(3)]  # (B,H,T,D)
        changed = v.clone(); changed[:,:,3:] += 10
        for causal in (True,False):
            mask = torch.ones(6,6,dtype=torch.bool).tril() if causal else None  # (T,T)
            before,_ = chapter.scaled_dot_product_attention(q,k,v,mask)
            after,_ = chapter.scaled_dot_product_attention(q,k,changed,mask)
            delta = float((before[:,:,:3]-after[:,:,:3]).abs().max())
            rows.append(dict(seed=seed, causal=causal, prefix_max_delta=delta))
            assert delta == 0 if causal else delta > 1
    return rows


def main(argv=None):
    return finish(13, run, SOURCES, argv)

if __name__ == '__main__':
    main()
