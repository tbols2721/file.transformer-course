"""Fit one reversal batch and measure generated exact matches on unseen inputs."""
import torch
from rt1_common import load, main as cli
SOURCES = ['code/lab_solution/my_transformer.py']

def batch(size, generator):
    src = torch.randint(3,13,(size,4),generator=generator)  # (B,S=4), fixed length isolates memorization
    answer = torch.cat([src.flip(1),torch.full((size,1),2)],dim=1)  # (B,T=5), ends in EOS
    decoder = torch.cat([torch.ones(size,1,dtype=torch.long),answer[:,:-1]],dim=1)
    return src,decoder,answer

@torch.no_grad()
def evaluate(model, data):
    model.eval()
    src,decoder,answer = data
    logits = model(src,decoder)  # (B,T,V)
    loss = torch.nn.functional.cross_entropy(logits.flatten(0,1),answer.flatten()).item()
    memory,mask = model.encode(src)
    ys = torch.ones(src.size(0),1,dtype=torch.long)  # (B,1), BOS
    for _ in range(answer.size(1)):
        next_id = model.decode(ys,memory,mask)[:,-1].argmax(-1,keepdim=True)
        ys = torch.cat([ys,next_id],dim=1)
    exact = (ys[:,1:]==answer).all(1).double().mean().item()
    return loss,exact

def run(smoke=False):
    """Fixed 16-example training batch, 64 disjoint held-out sequences, three seeds."""
    m = load(SOURCES[0]); rows=[]
    steps=2 if smoke else 120
    for seed in (0,1,2):
        torch.manual_seed(seed)
        gen = torch.Generator().manual_seed(1000+seed)
        train=batch(16,gen)
        seen={tuple(x) for x in train[0].tolist()}
        held=[]
        while len(held)<64:
            candidate=batch(1,gen)
            key=tuple(candidate[0][0].tolist())
            if key not in seen:
                held.append(candidate); seen.add(key)
        test=tuple(torch.cat([item[i] for item in held]) for i in range(3))
        model=m.Transformer(13,d_model=32,n_heads=4,n_layers=1,d_ff=64,dropout=0)
        opt=torch.optim.Adam(model.parameters(),lr=.003)
        for step in range(steps+1):
            if step in (0,steps):
                train_loss,train_exact=evaluate(model,train)
                held_loss,held_exact=evaluate(model,test)
                rows.append([seed,step,train_loss,held_loss,train_exact,held_exact])
            if step==steps:
                break
            model.train()
            opt.zero_grad(set_to_none=True)
            logits=model(train[0],train[1])  # (16,5,13)
            loss=torch.nn.functional.cross_entropy(logits.flatten(0,1),train[2].flatten())
            loss.backward(); opt.step()
        assert rows[-1][2] < rows[-2][2]
    return dict(columns=['seed','updates','train_CE_nats','heldout_CE_nats','train_exact_fraction','heldout_exact_fraction'],rows=rows)

def main(argv=None):
    return cli(run, '09', SOURCES, argv)
if __name__ == '__main__':
    main()
