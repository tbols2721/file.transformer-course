"""Separate shuffling content from shuffling content together with positions."""
import torch
from rt1_common import load, main as cli
SOURCES = ['code/transformer.py']

def run(smoke=False):
    """Paired encoder probes, no training, dropout disabled, three seeds."""
    m = load(SOURCES[0])
    rows = []
    for seed in (0,1,2):
        torch.manual_seed(seed)
        cfg = m.TransformerConfig(src_vocab=13,tgt_vocab=13,d_model=16,n_layers=2,n_heads=4,d_ff=32,dropout=0,max_len=8)
        model = m.Transformer(cfg).double().eval()
        ids = torch.tensor([[3,4,5,6,7]])  # (B=1,S=5)
        perm = torch.tensor([4,2,0,3,1])  # (S,)
        mask = m.make_pad_mask(ids)
        with torch.no_grad():
            x = model.src_embed(ids)  # (1,5,16)
            positioned = model.pos_enc(x)
            bare = model.encoder(x,mask)[:,perm]
            base = model.encoder(positioned,mask)[:,perm]
            for name, left, right in [
                ('no_positions',bare,model.encoder(x[:,perm],mask)),
                ('fixed_positions',base,model.encoder(model.pos_enc(x[:,perm]),mask)),
                ('move_positions_too',base,model.encoder(positioned[:,perm],mask))]:
                rows.append([seed,name,float((left-right).abs().max())])
        assert rows[-3][2] < 1e-12 and rows[-1][2] < 1e-12 and rows[-2][2] > 1e-3
    return dict(columns=['seed','arm','max_equivariance_error'], rows=rows)

def main(argv=None):
    return cli(run, '07', SOURCES, argv)
if __name__ == '__main__':
    main()
