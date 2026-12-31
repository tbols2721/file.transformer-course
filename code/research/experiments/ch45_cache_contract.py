"""Test eager/SDPA cache contracts across prefixes using the chapter's tiny Llama."""
from rt6_common import chapter, cli
import torch


def experiment(out, smoke, device):
    """Compare independent full-prefix logits with token-at-a-time cached logits."""
    tour = chapter('reading', 'hf_llama_tour')
    model = tour.tiny_model()
    rows = []
    for backend in ['eager', 'sdpa']:
        model.set_attn_implementation(backend)
        for length in ([4] if smoke else [4, 8, 16]):
            ids = torch.randint(1, 32, (1, length+3), generator=torch.Generator().manual_seed(length))
            seen = []
            handle = model.model.embed_tokens.register_forward_hook(lambda m,a,o: seen.append(a[0].shape[1]))
            with torch.no_grad():
                prefill = model(ids[:, :length], use_cache=True)
                cache = prefill.past_key_values
                errors = []
                cached_positions = seen[-1]
                # Include a common prefill in both execution-work counts.
                uncached_positions = seen[-1]
                for end in range(length+1, length+4):
                    inc = model(ids[:, end-1:end], past_key_values=cache, use_cache=True).logits
                    cached_positions += seen[-1]
                    full = model(ids[:, :end], use_cache=False).logits[:, -1:]
                    uncached_positions += seen[-1]
                    errors.append((inc-full).abs().max().item())
            handle.remove()
            rows.append(dict(backend=backend, prefix=length, max_error=max(errors),
                             cached_positions=cached_positions, uncached_positions=uncached_positions,
                             stored_kv_heads=cache.layers[0].keys.shape[1]))
    return dict(rows=rows, scope='random tiny CPU Llama; positions count, not a speed benchmark')


def summarize(r):
    return 'backend prefix cached_positions full_positions max_logit_error stored_KV_heads\n' + '\n'.join(
        f"{v['backend']} {v['prefix']} {v['cached_positions']} {v['uncached_positions']} {v['max_error']:.9f} {v['stored_kv_heads']}" for v in r['rows'])


def main(argv=None):
    return cli(45, experiment, summarize, argv)


if __name__ == '__main__':
    main()
