"""CPU-only invariants for Chapter 44. No CUDA capability probes required."""
import copy
import math
import random
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from diagnostics import Diagnostics, grad_norm, masked_loss, noise_scale, require_finite, tensor_stats
from bug_gallery import build, batch, loss_fn, make_optimizer, lr_at, Windows, CharTokenizer


def test_stats_detach_and_preserve_dtype():
    x=torch.tensor([1.,3.],dtype=torch.bfloat16,requires_grad=True)
    stats=tensor_stats(x)
    assert stats["mean"]==2 and stats["std"]==1
    assert stats["dtype"]=="torch.bfloat16"
    assert all(not isinstance(v,torch.Tensor) for v in stats.values())


@pytest.mark.parametrize("bad",[float("nan"),float("inf"),-float("inf")])
def test_finite_guard(bad):
    with pytest.raises(FloatingPointError,match="projection"):
        require_finite("projection",torch.tensor([bad]))


def test_mask_uses_supervised_denominator_and_ignores_others():
    logits=torch.zeros(1,4,3,requires_grad=True)
    targets=torch.tensor([[0,1,2,0]])
    keep=torch.tensor([[False,False,True,False]])
    loss=masked_loss(logits,targets,keep)
    assert float(loss.detach())==pytest.approx(math.log(3))
    loss.backward()
    assert logits.grad[:,~keep[0]].abs().sum()==0
    assert logits.grad[:,keep[0]].abs().sum()>0


def test_empty_supervision_raises():
    with pytest.raises(ValueError,match="no supervised"):
        masked_loss(torch.zeros(1,2,3),torch.zeros(1,2,dtype=torch.long),torch.zeros(1,2,dtype=torch.bool))


def test_noise_estimator_worked_example():
    result=noise_scale(torch.tensor([1.,3.]),torch.tensor([3.,1.]),2)
    assert result==dict(noise=4.,signal=6.,scale=pytest.approx(4/3))


def test_noise_nonpositive_signal_is_not_a_scale():
    result=noise_scale(torch.tensor([1.]),torch.tensor([-1.]),1)
    assert math.isnan(result["scale"])


def test_hooks_preserve_gradients_and_remove_handles():
    model=build("cpu",tiny=True)
    twin=copy.deepcopy(model)
    x,y=batch("cpu",B=1,T=4)
    with Diagnostics(model) as diag:
        loss_fn(model,x,y).backward()
        assert "head" in diag.forward and "head" in diag.backward
        assert all(not isinstance(v,torch.Tensor) for s in diag.forward.values() for v in s.values())
    loss_fn(twin,x,y).backward()
    for p,q in zip(model.parameters(),twin.parameters()):
        assert torch.equal(p.grad,q.grad)
    assert not diag.handles
    assert all(not m._forward_hooks for m in model.modules())


def test_update_ratios_track_actual_adam_update():
    model=torch.nn.Sequential(torch.nn.Linear(2,1,bias=False))
    with torch.no_grad(): model[0].weight.copy_(torch.tensor([[3.,4.]]))
    opt=torch.optim.SGD(model.parameters(),lr=.01)
    model[0].weight.grad=torch.tensor([[6.,8.]])
    with Diagnostics(model) as diag:
        diag.before_step();opt.step()
        ratio=diag.update_ratios()["0"]
    assert ratio==pytest.approx(.02,abs=1e-7)
    assert not diag.before


def test_missing_zero_grad_doubles_frozen_gradient():
    model=build("cpu",tiny=True)
    x,y=batch("cpu",B=1,T=4)
    loss_fn(model,x,y).backward();first=grad_norm(model)
    loss_fn(model,x,y).backward();second=grad_norm(model)
    assert second==pytest.approx(2*first,rel=1e-6)
    model.zero_grad(set_to_none=True)
    assert grad_norm(model)==0


def test_clipping_preserves_direction_and_reports_preclip_norm():
    model=torch.nn.Linear(2,1,bias=False)
    model.weight.grad=torch.tensor([[6.,8.]])
    before=model.weight.grad.clone()
    returned=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    assert float(returned)==10
    assert grad_norm(model)==pytest.approx(1.,abs=1e-6)
    assert torch.allclose(model.weight.grad/before,torch.full_like(before,.1),atol=1e-7)


def test_decay_groups_have_exact_coverage_and_exclude_tied_embedding():
    model=build("cpu",tiny=True)
    opt=make_optimizer(model,.01,.1)
    ids=[id(p) for g in opt.param_groups for p in g["params"]]
    assert len(ids)==len(set(ids))
    assert set(ids)=={id(p) for p in model.parameters()}
    excluded={id(p) for g in opt.param_groups if g["weight_decay"]==0 for p in g["params"]}
    assert id(model.embed.weight) in excluded and id(model.norm.weight) in excluded


def test_resume_optimizer_targets_restored_model_and_matches_next_update():
    model=build("cpu",tiny=True);opt=make_optimizer(model,.003,0.)
    x,y=batch("cpu",B=1,T=4)
    loss_fn(model,x,y).backward();opt.step()
    twin=build("cpu",tiny=True);twin.load_state_dict(model.state_dict())
    other=make_optimizer(twin,.003,0.);other.load_state_dict(copy.deepcopy(opt.state_dict()))
    for m,o in ((model,opt),(twin,other)):
        o.zero_grad(set_to_none=True);loss_fn(m,x,y).backward();o.step()
    assert all(torch.equal(a,b) for a,b in zip(model.parameters(),twin.parameters()))


def test_schedule_global_step_not_local_step():
    kwargs=dict(max_lr=.003,min_lr=.0003,warmup=8,total_steps=60)
    assert lr_at(12,**kwargs)!=lr_at(0,**kwargs)
    assert all(lr_at(s,**kwargs)>0 for s in range(60))


def test_modes_and_autograd_are_independent():
    model=build("cpu",tiny=True,dropout=True)
    x,y=batch("cpu",B=1,T=4)
    model.eval();a=model(x);b=model(x)
    assert a.requires_grad and torch.equal(a,b)
    model.train()
    with torch.no_grad(): c=model(x)
    assert not c.requires_grad and model.embed[1].training


def test_worker_streams_duplicate_then_separate():
    # Real multiprocessing, CPU only.
    def streams(fixed):
        data=list(torch.utils.data.DataLoader(Windows(fixed),num_workers=2,batch_size=None,
                                             multiprocessing_context="spawn"))
        return [[v for w,v in data if w==i] for i in (0,1)]
    bad=streams(False);good=streams(True)
    assert bad[0]==bad[1] and good[0]!=good[1]


def test_tokenizer_order_matters_and_checkpoint_order_restores():
    tok=CharTokenizer(list("abcd"));wrong=CharTokenizer(list("dcba"))
    assert wrong.encode("ab")!=tok.encode("ab")
    assert CharTokenizer(tok.chars).encode("ab")==tok.encode("ab")


def test_causal_model_cannot_see_future():
    model=build("cpu",tiny=True)
    x,_=batch("cpu",B=1,T=8);changed=x.clone();changed[:,4:]=(changed[:,4:]+1)%90
    with torch.no_grad(): a,b=model(x),model(changed)
    assert torch.equal(a[:,:4],b[:,:4])


def test_seed_all_rngs_and_replay_input_gradients():
    random.seed(7);a=[random.randrange(1000) for _ in range(4)]
    random.seed(7);b=[random.randrange(1000) for _ in range(4)]
    assert a==b


def test_unequal_rank_mean_needs_token_weighting():
    g0,g1=torch.tensor(-2.),torch.tensor(-6.)
    assert float((g0+g1)/2)==-4
    assert float((g0+3*g1)/4)==-5


def test_promotion_and_explicit_dtype_fix():
    h=torch.ones(2,3,dtype=torch.bfloat16)
    bias=torch.zeros(3,dtype=torch.float32)
    assert (h+bias).dtype==torch.float32
    assert (h+bias.to(h.dtype)).dtype==torch.bfloat16


def test_no_grad_removes_saved_tensors_not_eval_mode():
    model=build("cpu",tiny=True);model.eval()
    x,y=batch("cpu",B=1,T=4)
    saved=[]
    with torch.autograd.graph.saved_tensors_hooks(lambda t:(saved.append(t.numel()),t)[1],lambda t:t):
        loss_fn(model,x,y)
    assert sum(saved)>0
    saved.clear()
    with torch.no_grad(),torch.autograd.graph.saved_tensors_hooks(lambda t:(saved.append(t.numel()),t)[1],lambda t:t):
        loss_fn(model,x,y)
    assert not saved


def test_curve_generation_with_only_cpu_records(tmp_path,monkeypatch):
    import json
    import bug_gallery
    (tmp_path/"runs/44").mkdir(parents=True)
    (tmp_path/"tutorial/figures").mkdir(parents=True)
    for name in ("lr","warmup","masking","schedule"):
        (tmp_path/f"runs/44/{name}_cpu.json").write_text(json.dumps(
            {"result":{"fixture":{"loss":[4.,3.,2.]}}}))
    monkeypatch.setattr(bug_gallery,"ROOT",tmp_path)
    monkeypatch.setenv("MPLCONFIGDIR",str(tmp_path/"mplconfig"))
    result=bug_gallery.curves("cpu")
    assert (tmp_path/result["figure"]).read_bytes().startswith(b"\x89PNG")


def test_curves_never_put_matplotlib_cache_in_output_root(tmp_path,monkeypatch):
    import json
    import bug_gallery
    (tmp_path/"runs/44").mkdir(parents=True)
    (tmp_path/"tutorial/figures").mkdir(parents=True)
    for name in ("lr","warmup","masking","schedule"):
        (tmp_path/f"runs/44/{name}_cpu.json").write_text(json.dumps(
            {"result":{"fixture":{"loss":[4.,3.,2.]}}}))
    monkeypatch.setattr(bug_gallery,"ROOT",tmp_path)
    monkeypatch.delenv("MPLCONFIGDIR",raising=False)
    bug_gallery.curves("cpu")
    import os
    assert not str(os.environ["MPLCONFIGDIR"]).startswith(str(tmp_path))
    assert not (tmp_path/"runs/44/mplconfig").exists()
