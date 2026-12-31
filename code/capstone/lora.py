"""Small, explicit Qwen q/v LoRA SFT. No peft or accelerate dependency."""
import argparse
import json
import random
from pathlib import Path
import time
import torch
from torch import nn

MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'

class LoRALinear(nn.Module):
    def __init__(self, base, rank=8):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.A = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        nn.init.kaiming_uniform_(self.A, a=5**0.5)
        self.scale = 1.0  # alpha/r = 8/8
    def forward(self, x):
        delta = (x.float() @ self.A.T) @ self.B.T  # (..., rank) -> (..., out)
        return self.base(x) + (delta*self.scale).to(x.dtype)
    def merge(self):
        with torch.no_grad():
            self.base.weight.add_((self.scale*self.B@self.A).to(self.base.weight.dtype))
        return self.base

def attach(model):
    model.requires_grad_(False)
    names = []
    for name, layer in list(model.named_modules()):
        if isinstance(layer, nn.Linear) and name.rsplit('.', 1)[-1] in ('q_proj', 'v_proj'):
            # rpartition: a top-level layer has no dot, so its parent is '' (the model itself).
            parent, _, key = name.rpartition('.')
            setattr(model.get_submodule(parent), key, LoRALinear(layer))
            names.append(name)
    if not names:
        raise ValueError('No q_proj/v_proj linear layers found')
    return names

def rows():
    # Disjoint integer pairs, same task; a narrow formatting exercise, not a benchmark.
    items = []
    for a in range(20):
        for b in range(10):
            items.append({'messages': [
                {'role':'system', 'content':'Answer with one JSON object containing only the key sum.'},
                {'role':'user', 'content':f'Add {a} and {b}.'},
                {'role':'assistant', 'content':json.dumps({'sum':a+b})}]})
    random.Random(0).shuffle(items)
    return items[10:], items[:10]

def encode(tok, row, device):
    messages = row['messages']
    prefix = tok.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True)
    ids = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
    # Exact token-prefix check protects the loss mask from chat-template changes.
    if ids[:len(prefix)] != prefix:
        raise ValueError('chat generation prefix differs from training prefix')
    if len(ids) > 256 or len(ids) <= len(prefix):
        raise ValueError('example too long or has no supervised answer')
    x = torch.tensor([ids], device=device)  # (1,T)
    labels = x.clone()                     # (1,T)
    labels[:, :len(prefix)] = -100
    return x, labels

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('action', choices=['data','before','train','after','merge'])
    ap.add_argument('--out', default='work/chapters/ch37/C')
    ap.add_argument('--model', default=MODEL)
    ap.add_argument('--revision', default='main')
    ap.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    ap.add_argument('--epochs', type=int, choices=[1,2], default=1)
    ap.add_argument('--lr', type=float, default=0.0002)
    args = ap.parse_args()
    torch.manual_seed(0)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.action == 'data':
        train, held = rows()
        for name, values in [('train',train),('heldout',held)]:
            (out/f'{name}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in values))
        print(f'train={len(train)} heldout={len(held)}')
        return
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision,
        local_files_only=True, torch_dtype=torch.float32, attn_implementation='sdpa').to(args.device)
    model.config.use_cache = False
    train = [json.loads(s) for s in (out/'train.jsonl').read_text().splitlines()]
    held = [json.loads(s) for s in (out/'heldout.jsonl').read_text().splitlines()]
    names = []
    if args.action in ('train','after','merge'):
        names = attach(model)
    if args.action in ('after','merge'):
        ck = torch.load(out/'adapter.pt', map_location=args.device, weights_only=False)
        if ck['model'] != args.model or ck['revision'] != args.revision:
            raise ValueError('adapter model/revision mismatch')
        state = model.state_dict()
        for key, value in ck['state'].items():
            state[key].copy_(value)
    ctx = lambda: torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.device=='cuda')
    if args.action == 'train':
        if (out/'adapter.pt').exists():
            raise FileExistsError('Choose a fresh --out; preserve the previous adapter')
        params = [p for p in model.parameters() if p.requires_grad]
        total = sum(p.numel() for p in model.parameters())
        count = sum(p.numel() for p in params)
        print(f'trainable={count} total_with_adapters={total} fraction={count/total:.6%}')
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
        if args.device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        history = []
        supervised = 0
        for epoch in range(args.epochs):
            model.train()
            losses = []
            order = list(train)
            random.Random(epoch).shuffle(order)
            for row in order:
                x, labels = encode(tok,row,args.device)
                supervised += int((labels[:,1:]!=-100).sum())
                opt.zero_grad(set_to_none=True)
                with ctx():
                    loss = model(input_ids=x, labels=labels).loss
                if not torch.isfinite(loss):
                    raise ValueError('nonfinite loss; preserve log and lower LR')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params,1.0)
                opt.step()
                losses.append(float(loss.detach()))
            model.eval()
            with torch.no_grad(), ctx():
                vals = [float(model(input_ids=x, labels=y).loss)
                        for x,y in [encode(tok,r,args.device) for r in held]]
            rec = {'epoch':epoch+1,'train_loss':sum(losses)/len(losses),
                   'heldout_loss':sum(vals)/len(vals),'seconds':time.monotonic()-start}
            history.append(rec)
            print(json.dumps(rec),flush=True)
        state = {k:v.cpu() for k,v in model.state_dict().items() if k.endswith(('.A','.B'))}
        torch.save({'model':args.model,'revision':args.revision,'state':state},out/'adapter.pt')
        report = {'history':history,'trainable':count,'total_with_adapters':total,
                  'supervised_tokens':supervised,'steps':len(train)*args.epochs,
                  'peak_allocated_bytes':torch.cuda.max_memory_allocated() if args.device=='cuda' else None,
                  'peak_reserved_bytes':torch.cuda.max_memory_reserved() if args.device=='cuda' else None,
                  'args':vars(args),'torch':torch.__version__, 'targets':names}
        (out/'train.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report))
    elif args.action == 'merge':
        model.eval()
        x,_ = encode(tok,held[0],args.device)
        with torch.no_grad():
            before = model(input_ids=x).logits.float()  # (1,T,V), fp32 comparison
        for name in names:
            parent,key = name.rsplit('.',1)
            layer = model.get_submodule(name)
            setattr(model.get_submodule(parent),key,layer.merge())
        with torch.no_grad():
            after = model(input_ids=x).logits.float()   # (1,T,V)
        error = float((before-after).abs().max())
        print(f'merge_max_logit_difference={error:.8g}')
        if not torch.allclose(before,after,rtol=1e-3,atol=1e-3):
            raise ValueError('merge equivalence failed; do not export')
        model.save_pretrained(out/'merged')
        tok.save_pretrained(out/'merged')
    else:
        model.eval()
        result = []
        for row in held:
            prompt = tok.apply_chat_template(row['messages'][:-1],tokenize=False,add_generation_prompt=True)
            inputs = tok(prompt,return_tensors='pt').to(args.device)
            with torch.no_grad(), ctx():
                ids = model.generate(**inputs,max_new_tokens=64,do_sample=False,use_cache=True,
                                     pad_token_id=tok.eos_token_id)  # (1,T+new)
            answer = tok.decode(ids[0,inputs['input_ids'].shape[1]:],skip_special_tokens=True)
            rec = {'prompt':row['messages'][-2]['content'],'answer':answer,
                   'reference':row['messages'][-1]['content']}
            result.append(rec)
            print(json.dumps(rec),flush=True)
        (out/f'{args.action}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in result))

if __name__ == '__main__':
    main()
