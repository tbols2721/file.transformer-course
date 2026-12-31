"""CPU tests cover semantic equivalence, causality, layout and bad input."""
import struct
import torch
import pytest
from transformers import GPT2Config, GPT2LMHeadModel
from hf_llama_tour import tiny_model
from load_gpt2_into_lab import load_into_lab, estimate_mfu, GPT, GPTConfig
from gguf_reader import read_gguf, make_fixture


def test_mapping_logits_and_causality():
    torch.manual_seed(0)
    hf = GPT2LMHeadModel(GPT2Config(vocab_size=32,n_embd=16,n_layer=2,n_head=4,n_positions=16)).eval()
    hf.set_attn_implementation('eager')
    lab=load_into_lab(hf)
    ids=torch.tensor([[1,2,3,4]])
    with torch.no_grad():
        torch.testing.assert_close(lab(ids),hf(ids).logits,atol=1e-6,rtol=1e-5)
        changed=ids.clone(); changed[0,-1]=5
        torch.testing.assert_close(lab(ids)[:,:-1],lab(changed)[:,:-1])
    assert lab.embed.weight is lab.head.weight


def test_pretrained_gpt2_mapping():
    hf=GPT2LMHeadModel.from_pretrained('gpt2',local_files_only=True,attn_implementation='eager').eval()
    lab=load_into_lab(hf)
    ids=torch.tensor([[15496,11,616,1438,318]])
    with torch.no_grad():
        torch.testing.assert_close(lab(ids),hf(ids).logits,atol=2e-4,rtol=2e-4)


@pytest.mark.parametrize('backend',['eager','sdpa'])
def test_llama_cache_and_causality(backend):
    model=tiny_model(); model.set_attn_implementation(backend)
    ids=torch.tensor([[1,4,7,9]])
    with torch.no_grad():
        past=model(ids,use_cache=True).past_key_values
        incremental=model(torch.tensor([[3]]),past_key_values=past).logits
        full=model(torch.tensor([[1,4,7,9,3]]),use_cache=False).logits
        torch.testing.assert_close(incremental,full[:,-1:],atol=1e-6,rtol=1e-5)
    assert past.get_seq_length()==5
    assert torch.equal(model.generate(ids,max_new_tokens=3,do_sample=False,use_cache=True),
                       model.generate(ids,max_new_tokens=3,do_sample=False,use_cache=False))


def test_gguf_roundtrip(tmp_path):
    path=tmp_path/'weights.gguf'; model=make_fixture(path)
    meta,directory,start=read_gguf(path)
    assert meta['general.alignment']==32
    assert len(directory)==len(list(model.named_parameters()))
    with path.open('rb') as f:
        for (name,dims,kind,offset),(pname,p) in zip(directory,model.named_parameters()):
            assert name==pname and dims==tuple(reversed(p.shape)) and kind==0
            f.seek(start+offset)
            raw=f.read(4*p.numel())
            assert raw==p.detach().numpy().tobytes()


@pytest.mark.parametrize('raw',[b'NOPE',b'GGUF'+struct.pack('<I',2),b'GGUF'+struct.pack('<IQQ',3,1,0)])
def test_gguf_rejects_bad_or_truncated(tmp_path,raw):
    path=tmp_path/'bad.gguf'; path.write_bytes(raw)
    with pytest.raises(ValueError): read_gguf(path)


def test_mfu_scales_and_validates():
    model=GPT(GPTConfig(32,16,2,4,2,32,8))
    a=estimate_mfu(model,2,1,1e6)
    assert estimate_mfu(model,4,1,1e6)==2*a
    assert estimate_mfu(model,2,2,1e6)==a/2
    with pytest.raises(ValueError): estimate_mfu(model,2,0,1e6)
