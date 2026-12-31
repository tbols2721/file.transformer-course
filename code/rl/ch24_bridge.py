"""Reuse Ch24's actual GPT, tokenizer, sorting checker and learned reward model.
New GRPO loop; no changes to Ch24 code or figures. CPU-only, bounded stages.
"""
import argparse
import importlib.util
import json
import time
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
from grpo_min import group_normalize, grpo_loss

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "AUTHORING.md").is_file())
OUT = ROOT / "work/chapters/ch43"
spec = importlib.util.spec_from_file_location("post24", ROOT/"code/16_post_training.py")
post = importlib.util.module_from_spec(spec)
spec.loader.exec_module(post)


def world():
    corpus = post.build_corpus(np.random.default_rng(0), 400000)
    tok = post.ChatTokenizer(sorted(set(corpus)))
    cfg = post.GPTConfig(vocab_size=tok.vocab_size, d_model=128, n_layers=4,
                         n_heads=4, n_kv_heads=2, d_ff=352, max_seq_len=64)
    return corpus, tok, cfg


def load(name, cfg):
    model = post.GPT(cfg)
    model.load_state_dict(torch.load(OUT/f"{name}.pt", weights_only=True, map_location="cpu"))
    return model.eval()


def prepare(stage):
    torch.manual_seed(0)
    corpus,tok,cfg = world()
    if stage == "base":
        model = post.GPT(cfg)
        post.pretrain(model,torch.tensor(tok.encode(corpus)),500,48,64,2e-3)
        torch.save(model.state_dict(),OUT/"base.pt")
        print(f"saved_base parameters={model.num_params()} corpus_characters={len(corpus)}")
    elif stage == "sft":
        model = load("base",cfg)
        rng = np.random.default_rng(1)
        examples = [(post.sort_prompt(xs),post.sort_answer(xs)) for xs in [post.random_list(rng) for _ in range(256)]]
        post.sft(model,tok,examples,150,64,3e-4,rng=np.random.default_rng(2))
        torch.save(model.state_dict(),OUT/"sft.pt")
        lists = [post.random_list(np.random.default_rng(i+100)) for i in range(120)]
        print(f"saved_sft greedy_accuracy={post.chat_accuracy(model,tok,lists):.6f}")
    elif stage == "rm":
        model = load("sft",cfg)
        rng = np.random.default_rng(3)
        lists = [post.random_list(rng) for _ in range(1536)]
        torch.manual_seed(3)
        samples = post.sample_sorting(model,tok,lists,G=4,temperature=1.)
        train,test = [],[]
        for i,(xs,group) in enumerate(zip(lists,samples)):
            texts = [post.completion_text(tok,c) for _,c in group]
            seqs = [post.full_sequence(tok,p,c) for p,c in group]
            good = [post.is_sorted_text(t) for t in texts]
            for a in range(4):
                for b in range(a+1,4):
                    if good[a] == good[b]: continue
                    w,l = (a,b) if good[a] else (b,a)
                    (train if i<1228 else test).append((seqs[w],seqs[l]))
        rm = post.RewardModel(model)
        loss = post.train_reward_model(rm,tok,train,300,32,1e-4,np.random.default_rng(4))
        torch.save(rm.state_dict(),OUT/"rm.pt")
        print(f"saved_rm train_pairs={len(train)} test_pairs={len(test)} loss={loss:.6f} test_pair_accuracy={post.pairwise_accuracy(rm,tok,test):.6f}")


def token_stats(policy,ref,ids,mask):
    logp = policy(ids[:,:-1]).log_softmax(-1)  # (N,T-1,V)
    with torch.no_grad():
        ref_logp = ref(ids[:,:-1]).log_softmax(-1)  # (N,T-1,V)
    selected = logp.gather(-1,ids[:,1:,None]).squeeze(-1)  # (N,T-1)
    kl = (logp.exp()*(logp-ref_logp)).sum(-1)  # (N,T-1)
    entropy = -(logp.exp()*logp).sum(-1)  # (N,T-1)
    return selected,kl,entropy,mask[:,1:]  # (N,T-1) each


@torch.no_grad()
def evaluate(policy,ref,rm,tok,lists):
    samples = post.sample_sorting(policy,tok,lists,G=4,temperature=1.)
    ids,mask,seqs,texts,xs = post.batch_from_samples(tok,lists,samples)
    _,kl,entropy,m = token_stats(policy,ref,ids,mask)
    return dict(reward=float(post.reward_scores(rm,tok,seqs).mean()),
                accuracy=float(np.mean([post.is_correct(x,t) for x,t in zip(xs,texts)])),
                kl=float((kl*m).sum(-1).mean()), length=float(m.sum(-1).mean()),
                entropy=float((entropy*m).sum()/m.sum()))


def train(mode,steps=200):
    _,tok,cfg = world()
    policy = load("sft",cfg)
    ref = deepcopy(policy).requires_grad_(False)
    rm = post.RewardModel(policy)
    rm.load_state_dict(torch.load(OUT/"rm.pt",weights_only=True,map_location="cpu"))
    rm.eval().requires_grad_(False)
    eval_rng = np.random.default_rng(100)
    held = [post.random_list(eval_rng) for _ in range(120)]
    torch.manual_seed(11)
    initial = evaluate(policy,ref,rm,tok,held)
    print("initial",json.dumps(initial,sort_keys=True))
    beta = 0.2 if mode == "checker" else 0.0
    rng = np.random.default_rng(6)
    pool = [post.random_list(np.random.default_rng(5+i)) for i in range(4096)]
    opt = torch.optim.AdamW(policy.parameters(),lr=5e-5,weight_decay=0.)
    hist = []
    torch.manual_seed(10)
    for step in range(steps):
        lists = [pool[i] for i in rng.integers(len(pool),size=8)]
        samples = post.sample_sorting(policy,tok,lists,G=8,temperature=1.)
        ids,mask,seqs,texts,xs = post.batch_from_samples(tok,lists,samples)
        with torch.no_grad():
            reward = (torch.tensor([float(post.is_correct(x,t)) for x,t in zip(xs,texts)])
                      if mode == "checker" else post.reward_scores(rm,tok,seqs))  # (B*G,)
            advantage = group_normalize(reward.view(8,8)).flatten()  # (B*G,)
            old,_,_,_ = token_stats(policy,ref,ids,mask)  # (B*G,T-1)
        # One epoch: matches Ch24's inactive first-step clip, but uses explicit old logits.
        new,kl,entropy,m = token_stats(policy,ref,ids,mask)
        if mode == "proxy":
            # Ch24's sequence-summed surrogate, to reproduce its pressure and lr scale.
            loss = -(advantage*((new-old).exp()*m).sum(-1)).mean() + beta*(kl*m).sum(-1).mean()
        else:
            loss = grpo_loss(new,old,advantage,m,kl,beta)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(),1.)
        opt.step()
        hist.append(dict(step=step+1,reward=float(reward.mean()),
                         accuracy=float(np.mean([post.is_correct(x,t) for x,t in zip(xs,texts)])),
                         kl=float((kl.detach()*m).sum(-1).mean()),length=float(m.sum(-1).mean())))
        if (step+1)%50 == 0: print(mode,json.dumps(hist[-1],sort_keys=True))
    torch.manual_seed(11)
    final = evaluate(policy,ref,rm,tok,held)
    print("final",json.dumps(final,sort_keys=True))
    torch.save(policy.state_dict(),OUT/f"sorting_{mode}.pt")
    (OUT/f"sorting_{mode}.json").write_text(json.dumps(dict(initial=initial,final=final,history=hist),indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--prepare",choices=["base","sft","rm"])
    p.add_argument("--train",choices=["checker","proxy"])
    p.add_argument("--steps",type=int,default=200)
    args = p.parse_args()
    torch.set_num_threads(4)
    OUT.mkdir(parents=True,exist_ok=True)
    start = time.monotonic()
    if args.prepare: prepare(args.prepare)
    if args.train: train(args.train,args.steps)
    print(f"CPU_stage_seconds={time.monotonic()-start:.3f}")
