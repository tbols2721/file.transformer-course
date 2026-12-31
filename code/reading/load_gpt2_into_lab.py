"""GPT-2 compatibility subclass with Chapter 19 names; never edits the lab."""
import sys
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab_gpt.my_gpt import GPT, GPTConfig


class GPT2Attention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.wq, self.wk, self.wv, self.wo = [nn.Linear(d, d) for _ in range(4)]

    def forward(self, x):
        b, t, d = x.shape  # (B,T,D)
        q, k, v = [w(x).view(b,t,self.heads,d//self.heads).transpose(1,2)
                   for w in (self.wq,self.wk,self.wv)]  # each (B,H,T,D/H)
        a = (q @ k.transpose(-2,-1)) / (d//self.heads)**0.5  # (B,H,T,T)
        mask = torch.ones(t,t,device=x.device,dtype=torch.bool).tril()
        a = a.masked_fill(~mask, torch.finfo(a.dtype).min).softmax(-1)
        return self.wo((a @ v).transpose(1,2).reshape(b,t,d))  # (B,T,D)


class GPT2MLP(nn.Module):
    def __init__(self,d,inner):
        super().__init__()
        self.w1, self.w2 = nn.Linear(d,inner), nn.Linear(inner,d)

    def forward(self,x):
        # HF GPT-2's gelu_new is the tanh approximation, not nanoGPT's default GELU.
        return self.w2(F.gelu(self.w1(x), approximate='tanh'))  # (B,T,D)


class GPT2Block(nn.Module):
    def __init__(self,d,heads,inner,eps):
        super().__init__()
        self.attn_norm, self.ffn_norm = nn.LayerNorm(d,eps), nn.LayerNorm(d,eps)
        self.attn, self.ffn = GPT2Attention(d,heads), GPT2MLP(d,inner)

    def forward(self,x):
        x = x + self.attn(self.attn_norm(x))  # (B,T,D)
        return x + self.ffn(self.ffn_norm(x))  # (B,T,D)


class GPT2CompatibleLab(GPT):
    """Inference adapter: inherits num_params; cache/generate from the lab are unsupported."""
    def __init__(self,c):
        nn.Module.__init__(self)
        if c.add_cross_attention or c.activation_function != 'gelu_new' or c.scale_attn_by_inverse_layer_idx or c.reorder_and_upcast_attn or not c.scale_attn_weights:
            raise ValueError('Only standard decoder-only GPT-2 is supported')
        d = c.n_embd
        self.cfg = GPTConfig(c.vocab_size,d,c.n_layer,c.n_head,c.n_head,c.n_inner or 4*d,c.n_positions)
        self.embed = nn.Embedding(c.vocab_size,d)
        self.position = nn.Embedding(c.n_positions,d)
        self.blocks = nn.ModuleList([GPT2Block(d,c.n_head,c.n_inner or 4*d,c.layer_norm_epsilon) for _ in range(c.n_layer)])
        self.norm = nn.LayerNorm(d,c.layer_norm_epsilon)
        self.head = nn.Linear(d,c.vocab_size,bias=False)
        self.head.weight = self.embed.weight

    def forward(self,idx,cache=None):
        if cache is not None:
            raise ValueError('Compatibility adapter has no cache')
        if idx.shape[1] > self.cfg.max_seq_len:
            raise ValueError('Context too long')
        pos = torch.arange(idx.shape[1],device=idx.device)  # (T,)
        x = self.embed(idx) + self.position(pos)  # (B,T,D)
        for block in self.blocks:
            x = block(x)  # (B,T,D)
        return self.head(self.norm(x))  # (B,T,V)


def map_gpt2_keys(state, layers):
    """Conv1D stores (input,output); Linear stores (output,input)."""
    mapped = {'embed.weight':state['transformer.wte.weight'],
              'head.weight':state['lm_head.weight'],
              'position.weight':state['transformer.wpe.weight']}
    for suffix in ('weight','bias'):
        mapped[f'norm.{suffix}'] = state[f'transformer.ln_f.{suffix}']
    for i in range(layers):
        src, dst = f'transformer.h.{i}.', f'blocks.{i}.'
        for hf,lab in [('ln_1','attn_norm'),('ln_2','ffn_norm')]:
            for suffix in ('weight','bias'):
                mapped[dst+lab+'.'+suffix] = state[src+hf+'.'+suffix]
        # Split output columns for Q,K,V before transposing each weight.
        for suffix in ('weight','bias'):
            pieces = state[src+'attn.c_attn.'+suffix].chunk(3,dim=-1)
            for lab,piece in zip(('wq','wk','wv'),pieces):
                mapped[dst+'attn.'+lab+'.'+suffix] = piece.T.contiguous() if suffix=='weight' else piece
        for hf,lab in [('attn.c_proj','attn.wo'),('mlp.c_fc','ffn.w1'),('mlp.c_proj','ffn.w2')]:
            mapped[dst+lab+'.weight'] = state[src+hf+'.weight'].T.contiguous()
            mapped[dst+lab+'.bias'] = state[src+hf+'.bias']
    return mapped


def load_into_lab(hf):
    model = GPT2CompatibleLab(hf.config).eval()
    model.load_state_dict(map_gpt2_keys(hf.state_dict(),hf.config.n_layer),strict=True)
    return model


def estimate_mfu(model, sequences, seconds, peak_flops):
    """nanoGPT-style estimate; denominator must describe the measured device."""
    if seconds <= 0 or peak_flops <= 0 or sequences <= 0:
        raise ValueError('Positive time, peak FLOPS, and sequence count required')
    c = model.cfg
    flops_per_token = 6*model.num_params() + 12*c.n_layers*c.d_model*c.max_seq_len
    return flops_per_token*c.max_seq_len*sequences/seconds/peak_flops


def main():
    from transformers import GPT2LMHeadModel
    torch.manual_seed(0)
    hf = GPT2LMHeadModel.from_pretrained('gpt2',local_files_only=True,attn_implementation='eager').eval()
    model = load_into_lab(hf)
    ids = torch.tensor([[15496,11,616,1438,318]])  # (B,T)
    with torch.no_grad():
        ref, got = hf(ids).logits, model(ids)
    error = (ref-got).abs().max().item()
    torch.testing.assert_close(got,ref,atol=2e-4,rtol=2e-4)
    print('HF GPT-2 pretrained parameters',model.num_params())
    print('mapped keys',len(map_gpt2_keys(hf.state_dict(),hf.config.n_layer)))
    print('logits',tuple(got.shape),'max absolute error',f'{error:.9f}')
    print('argmax equal',torch.equal(ref.argmax(-1),got.argmax(-1)))
    lab = GPT(GPTConfig(32,16,2,4,2,32,8))
    print('MFU arithmetic inputs: params',lab.num_params(),'L',2,'D',16,'T',8,'sequences',2,'seconds',1,'hypothetical peak',1000000)
    print('estimated FLOPs',6*lab.num_params()+12*2*16*8)
    print('illustrative MFU',f'{estimate_mfu(lab,2,1,1000000):.6f}')

if __name__=='__main__':
    main()
