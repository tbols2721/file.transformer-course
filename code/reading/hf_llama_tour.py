"""CPU shape tour; no downloaded weights or optional attention kernels."""
from pathlib import Path
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.models.llama import modeling_llama


def tiny_model():
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
                      num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=32,
                      bos_token_id=1, eos_token_id=None, pad_token_id=0)
    return LlamaForCausalLM(cfg).eval()


def shape(value):
    if isinstance(value, torch.Tensor):
        return str(tuple(value.shape))
    if isinstance(value, (tuple, list)):
        return '[' + ', '.join(shape(v) for v in value) + ']'
    if hasattr(value, 'last_hidden_state'):
        return shape(value.last_hidden_state)
    return type(value).__name__


def main(folder=Path('work/chapters/ch45/tiny-llama')):
    model = tiny_model()
    model.set_attn_implementation('eager')
    ids = torch.tensor([[1, 4, 7, 9]])  # (B=1,T=4)
    hooks = []
    for name, module in model.named_modules():
        if name and (not list(module.children()) or name.endswith(('self_attn','mlp'))
                     or '.layers.' in name and name.count('.') == 2):
            hooks.append(module.register_forward_hook(
                lambda m, args, out, n=name: print(n, shape(out))))
    original = modeling_llama.eager_attention_forward
    def attention_trace(module, query, key, value, attention_mask, **kwargs):
        # Q: (B,H,T,Dh); K,V: (B,Hkv,Tpast+T,Dh); mask: (B,1,T,Tpast+T).
        print('attention layer', module.layer_idx, 'Q', shape(query),
              'K', shape(key), 'V', shape(value), 'mask', shape(attention_mask))
        return original(module, query, key, value, attention_mask, **kwargs)
    modeling_llama.eager_attention_forward = attention_trace
    try:
        with torch.no_grad():
            out = model(ids, labels=ids, use_cache=True)
    finally:
        modeling_llama.eager_attention_forward = original
    for hook in hooks:
        hook.remove()
    print('logits', tuple(out.logits.shape), 'loss', f'{out.loss.item():.6f}')
    print('cache', tuple(out.past_key_values.layers[0].keys.shape))
    with torch.no_grad():
        cached = model(torch.tensor([[3]]), past_key_values=out.past_key_values).logits
        full = model(torch.cat([ids, torch.tensor([[3]])], dim=1), use_cache=False).logits[:, -1:]
    print('incremental max error', f'{(cached-full).abs().max().item():.9f}')
    for backend in ('eager', 'sdpa'):
        model.set_attn_implementation(backend)
        seen = []
        hook = model.model.embed_tokens.register_forward_hook(lambda m,a,o: seen.append(a[0].shape[1]))
        for cache in (True, False):
            seen.clear()
            generated = model.generate(ids, max_new_tokens=3, do_sample=False, use_cache=cache)
            print(backend, 'cache', cache, 'input lengths', seen, 'ids', generated.tolist())
        hook.remove()
    model.save_pretrained(folder, safe_serialization=True)
    restored = LlamaForCausalLM.from_pretrained(folder, local_files_only=True).eval()
    with torch.no_grad():
        print('safetensors reload equal', torch.allclose(model(ids).logits, restored(ids).logits))

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('work/chapters/ch45/tiny-llama'))
    main(parser.parse_args().out)
