"""Chapter 44: intentionally synchronous, bounded debugging instrumentation.

Hooks retain scalar summaries only, never the original graph or activations.
Do not use this every-step dashboard to benchmark asynchronous GPU execution.
"""
import math
import torch


def tensor_stats(t):
    dtype = str(t.dtype)
    t = t.detach().float()  # (...) summary arithmetic in fp32
    finite = torch.isfinite(t)
    good = t[finite]  # (Nfinite,)
    return dict(dtype=dtype, finite=bool(finite.all()),
                mean=float(good.mean()) if good.numel() else math.nan,
                std=float(good.std(unbiased=False)) if good.numel() else math.nan,
                maxabs=float(good.abs().max()) if good.numel() else math.nan)


def require_finite(name, t):
    if not torch.isfinite(t).all():
        raise FloatingPointError(f"{name}: nonfinite tensor")


def grad_norm(model):
    terms = [p.grad.detach().float().square().sum() for p in model.parameters()
             if p.grad is not None]
    return float(torch.stack(terms).sum().sqrt()) if terms else 0.0


def masked_loss(logits, targets, keep):
    """Average over supervised positions, not padded/ignored positions."""
    import torch.nn.functional as F
    if not keep.any():
        raise ValueError("no supervised tokens")
    loss = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(),
                           reduction="none").view_as(targets)  # (B,T)
    return loss[keep].mean()  # ()


def noise_scale(g1, g2, microbatch):
    """Two independent microbatch mean gradients; noisy illustrative estimator.

    noise is trace(Cov(g_micro)); signal is corrected ||E[g]||^2.
    Return NaN rather than claim a meaningful scale with nonpositive signal.
    """
    g1, g2 = g1.double(), g2.double()  # (N,) each
    noise = float((g1 - g2).square().sum() / 2)
    signal = float(((g1 + g2) / 2).square().sum()) - noise / 2
    return dict(noise=noise, signal=signal,
                scale=microbatch * noise / signal if signal > 0 else math.nan)


class Diagnostics:
    def __init__(self, model):
        self.model = model
        self.forward, self.backward, self.handles = {}, {}, []
        self.before = {}
        for name, module in model.named_modules():
            if name and not list(module.children()):
                self.handles.append(module.register_forward_hook(self._hook(name)))

    def _hook(self, name):
        def capture(module, inputs, output):
            if not isinstance(output, torch.Tensor) or not output.is_floating_point():
                return
            stats = tensor_stats(output)
            stats["dtype"] = str(output.dtype)
            self.forward[name] = stats
            if output.requires_grad:
                output.register_hook(lambda g: self._backward(name, g))
        return capture

    def _backward(self, name, gradient):
        self.backward[name] = tensor_stats(gradient)
        # Returning None preserves the gradient that autograd will propagate.

    def before_step(self):
        self.before = {n: p.detach().clone() for n, p in self.model.named_parameters()}

    def update_ratios(self):
        # Aggregate squared norms over parameters with the same module prefix.
        totals = {}
        for name, p in self.model.named_parameters():
            old = self.before[name]
            layer = name.rsplit(".", 1)[0]
            delta = float((p.detach().float() - old.float()).square().sum())
            weight = float(old.float().square().sum())
            a, b = totals.get(layer, (0.0, 0.0))
            totals[layer] = (a + delta, b + weight)
        self.before.clear()
        return {n: math.sqrt(a) / max(math.sqrt(b), 1e-12)
                for n, (a, b) in totals.items()}

    def dashboard(self, step, loss, optimizer, norm, ratios, tokens, seconds):
        device = next(self.model.parameters()).device
        if device.type == "cuda":
            allocated = torch.cuda.memory_allocated(device)
            reserved = torch.cuda.memory_reserved(device)
            peak = torch.cuda.max_memory_allocated(device)
        else:
            allocated = reserved = peak = 0
        print(f"step={step} loss={loss:.4f} lr={optimizer.param_groups[0]['lr']:.3g} "
              f"|g|={norm:.4f} tok/s={tokens/seconds:.1f} "
              f"allocated={allocated} reserved={reserved} peak={peak}")
        for name in ("embed", "blocks.0.attn.wq", "head"):
            if name in self.forward:
                s = self.forward[name]
                b = self.backward.get(name, {})
                print(f"  {name}: mean={s['mean']:.4f} std={s['std']:.4f} "
                      f"max={s['maxabs']:.4f} finite={s['finite']} dtype={s['dtype']} "
                      f"backward_max={b.get('maxabs', math.nan):.4f} "
                      f"update/weight={ratios.get(name, math.nan):.4f}")

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
