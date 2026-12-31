import torch
from lora import LoRALinear, attach, rows

def test_lora_initial_update_and_merge():
    torch.manual_seed(0)
    base = torch.nn.Linear(7,5)
    layer = LoRALinear(base,rank=2)
    x = torch.randn(3,7)
    assert torch.equal(layer(x),base(x))
    original = base.weight.detach().clone()
    opt = torch.optim.SGD([layer.A,layer.B],lr=0.1)
    layer(x).square().mean().backward()
    assert base.weight.grad is None
    opt.step()
    assert torch.equal(base.weight,original)
    expected = layer(x).detach()
    assert not torch.equal(expected,base(x))
    torch.testing.assert_close(layer.merge()(x),expected)

def test_targets_and_split():
    model = torch.nn.Module()
    model.q_proj = torch.nn.Linear(7,5)
    model.v_proj = torch.nn.Linear(7,3)
    model.k_proj = torch.nn.Linear(7,3)
    # attach expects real models' dotted module paths.
    wrapped = torch.nn.Sequential(model)
    assert attach(wrapped) == ['0.q_proj','0.v_proj']
    assert not model.k_proj.weight.requires_grad
    train,held = rows()
    assert len(train)==190 and len(held)==10
    prompts = lambda data: {r['messages'][1]['content'] for r in data}
    assert prompts(train).isdisjoint(prompts(held))

def test_assistant_mask_and_prefix_guard():
    from lora import encode
    class Tokenizer:
        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            return [1,2,3] if add_generation_prompt else [1,2,3,4,5]
    x,labels = encode(Tokenizer(),{'messages':[{},{}]},'cpu')
    assert labels.tolist()==[[-100,-100,-100,4,5]]
    assert x.tolist()==[[1,2,3,4,5]]
    class Broken(Tokenizer):
        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            return [9] if add_generation_prompt else [1,2]
    import pytest
    with pytest.raises(ValueError,match='prefix'):
        encode(Broken(),{'messages':[{},{}]},'cpu')

def test_real_qwen_class_cpu_training_and_merge():
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=32,hidden_size=32,
        intermediate_size=64,num_hidden_layers=2,num_attention_heads=4,
        num_key_value_heads=2,max_position_embeddings=64))
    names = attach(model)
    assert len(names)==4
    x=torch.tensor([[1,2,3,4,5]])
    labels=x.clone()
    labels[:,:3]=-100
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=0.001)
    loss=model(input_ids=x,labels=labels).loss
    assert torch.isfinite(loss)
    loss.backward()
    opt.step()
    model.eval()
    with torch.no_grad():
        before=model(input_ids=x).logits
    for name in names:
        parent,key=name.rsplit('.',1)
        setattr(model.get_submodule(parent),key,model.get_submodule(name).merge())
    with torch.no_grad():
        after=model(input_ids=x).logits
    torch.testing.assert_close(before,after,atol=1e-5,rtol=1e-5)


def test_attach_wraps_a_top_level_layer():
    """A target layer directly on the model has no parent name; attach() used to raise ValueError."""
    class Flat(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(4, 4)
            self.other = torch.nn.Linear(4, 4)
            self.block = torch.nn.ModuleDict({'v_proj': torch.nn.Linear(4, 4)})
    model = Flat()
    assert attach(model) == ['q_proj', 'block.v_proj']
    assert isinstance(model.q_proj, LoRALinear) and isinstance(model.block['v_proj'], LoRALinear)
    assert isinstance(model.other, torch.nn.Linear)
    assert sorted(n for n, p in model.named_parameters() if p.requires_grad) == [
        'block.v_proj.A', 'block.v_proj.B', 'q_proj.A', 'q_proj.B']
