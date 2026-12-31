"""Cheap executable guards for historical failure mechanisms; boundaries are explicit."""
import importlib.util
import subprocess
import sys
import pytest
import torch
from .support import CODE


@pytest.mark.unit
@pytest.mark.regression
@pytest.mark.parametrize('backend,device',[('nccl','cuda:0'),('gloo','cpu')])
def test_reduction_selects_compatible_device(monkeypatch,backend,device):
    import train_gpu
    seen=[]
    real_tensor=torch.tensor
    monkeypatch.setattr(train_gpu.dist,'get_backend',lambda:backend)
    monkeypatch.setattr(torch.cuda,'current_device',lambda:0)
    def fake_tensor(*args,**kwargs):
        seen.append(str(kwargs.pop('device')))
        return real_tensor(*args,**kwargs)
    monkeypatch.setattr(torch,'tensor',fake_tensor)
    monkeypatch.setattr(train_gpu.dist,'all_reduce',lambda t,**kw:t.mul_(2))
    assert train_gpu.all_reduce_mean(3.,2)==3.
    assert seen==[device]


@pytest.mark.contract
def test_unresponsive_child_has_a_deadline():
    with pytest.raises(subprocess.TimeoutExpired):
        subprocess.run([sys.executable,'-c','import time; time.sleep(5)'],timeout=.1,check=True)


@pytest.mark.unit
def test_post_training_loss_contracts():
    spec=importlib.util.spec_from_file_location('ch62_post',CODE/'16_post_training.py')
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    chosen=torch.tensor([.3,-1.],requires_grad=True)  # (pairs,)
    rejected=torch.tensor([.1,.5],requires_grad=True)  # (pairs,)
    loss=module.bradley_terry_loss(chosen,rejected); loss.backward()
    assert (chosen.grad<0).all() and (rejected.grad>0).all()
    loss,_=module.dpo_loss(torch.zeros(2),torch.zeros(2),torch.zeros(2),torch.zeros(2),.1)
    torch.testing.assert_close(loss,torch.log(torch.tensor(2.)))
    torch.testing.assert_close(module.group_normalize(torch.ones(2,3)),torch.zeros(2,3))
