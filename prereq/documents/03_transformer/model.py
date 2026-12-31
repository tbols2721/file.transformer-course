"""A tiny original-style encoder/decoder Transformer, with manual derivatives.

Reference: Vaswani et al., https://arxiv.org/html/1706.03762v7, sections 3.1–3.5.
All floating-point computation uses NumPy float64. There is one encoder layer
and one decoder layer. Each residual addition is followed by layer normalization
(post-norm), as in the original paper. The decoder input must be shifted right:
for targets [a,b,c], supply [BOS,a,b]. Causal masking alone does not perform this
shift. This module intentionally has no optimizer or dataset policy.

Departures from the paper: tiny dimensions, one layer, untied source/target/output
weights, no dropout, no label smoothing, no padding, no beam search, and a fixed
output length rather than EOS stopping. This is an educational mechanism
recreation, not a reproduction of machine-translation or BLEU results.

Axis notation: B=batch, S=source positions, T=target positions, D=model width,
H=heads, K=D/H=head width, V=vocabulary. Parameters are ordinary mutable arrays;
an optimizer may update them in place between calls. Do not modify parameters or
primitive inputs between a forward call and its matching backward call.
"""

import math

import numpy as np


def _positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _float_array(value, name):
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must contain real values")
    result = np.asarray(value, dtype=np.float64)
    if result.size == 0 or not np.isfinite(result).all():
        raise ValueError(f"{name} must contain nonempty finite real values")
    return result


def sinusoidal_positions(length, d_model):
    """Return (length,D) positions, starting at zero, using paper section 3.5.

    Even channel 2i uses sine; odd channel 2i+1 uses cosine at the same frequency.
    Odd widths are supported by omitting the last unpaired cosine channel.
    """
    length = _positive_integer(length, "length")
    d_model = _positive_integer(d_model, "d_model")
    frequencies = np.exp(-math.log(10000.0) * np.arange(0, d_model, 2) / d_model)
    angles = np.arange(length, dtype=np.float64)[:, None] * frequencies[None, :]
    result = np.empty((length, d_model), dtype=np.float64)
    result[:, 0::2] = np.sin(angles)
    result[:, 1::2] = np.cos(angles[:, :d_model // 2])
    return result


def attention_forward(q, k, v, keep=None):
    """Return scaled dot-product attention and its backward cache.

    Q (...,T,K), K (...,S,K), V (...,S,Dv) must have identical leading axes.
    A boolean keep mask broadcasts to (...,T,S); True permits that edge. Every
    query must retain at least one key. Masked probabilities are exactly zero.
    Softmax is over source/key positions, the last score axis.
    """
    q, k, v = (_float_array(value, name) for value, name in ((q, "q"), (k, "k"), (v, "v")))
    if min(q.ndim, k.ndim, v.ndim) < 2:
        raise ValueError("attention inputs must have at least two axes")
    if not (q.shape[:-2] == k.shape[:-2] == v.shape[:-2]):
        raise ValueError("attention leading axes must match exactly")
    if q.shape[-1] != k.shape[-1] or k.shape[-2] != v.shape[-2]:
        raise ValueError("query/key widths and key/value sequence lengths must match")
    scale = 1.0 / math.sqrt(q.shape[-1])
    scores = (q @ np.swapaxes(k, -1, -2)) * scale
    if not np.isfinite(scores).all():
        raise ValueError("attention scores overflowed")
    if keep is not None:
        keep = np.asarray(keep)
        if keep.dtype != np.bool_:
            raise ValueError("keep must be a boolean mask")
        try:
            keep = np.broadcast_to(keep, scores.shape)
        except ValueError as error:
            raise ValueError("keep must broadcast to the attention score shape") from error
        if not keep.any(axis=-1).all():
            raise ValueError("every query must keep at least one key")
        scores = np.where(keep, scores, -np.inf)
    weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
    weights /= weights.sum(axis=-1, keepdims=True)
    output = weights @ v
    return output, (q, k, v, weights, scale)


def attention(q, k, v, keep=None):
    """Return only the attention output; use attention_forward for its cache."""
    return attention_forward(q, k, v, keep)[0]


def attention_backward(dout, cache):
    """Vector-Jacobian product for attention: return dQ, dK, dV.

    For one softmax row p with incoming gradient g, its logit derivative is
    p * (g - sum(p*g)). Zero masked probabilities also zero masked derivatives.
    """
    q, k, v, weights, scale = cache
    dout = _float_array(dout, "dout")
    if dout.shape != q.shape[:-1] + (v.shape[-1],):
        raise ValueError("dout shape must equal the attention output shape")
    dweights = dout @ np.swapaxes(v, -1, -2)
    dscores = weights * (dweights - (dweights * weights).sum(axis=-1, keepdims=True))
    dq = (dscores @ k) * scale
    dk = (np.swapaxes(dscores, -1, -2) @ q) * scale
    dv = np.swapaxes(weights, -1, -2) @ dout
    return dq, dk, dv


def token_cross_entropy(logits, targets):
    """Mean negative log-probability per token and its logit derivative.

    Computes log probabilities through log-sum-exp; it never takes log of an
    underflowed probability. Targets have shape logits.shape[:-1].
    """
    logits = _float_array(logits, "logits")
    targets = np.asarray(targets)
    if logits.ndim < 2 or targets.shape != logits.shape[:-1]:
        raise ValueError("target shape must equal logits.shape[:-1]")
    if targets.dtype.kind not in "iu" or (targets < 0).any() or (targets >= logits.shape[-1]).any():
        raise ValueError("targets must be integer vocabulary indices")
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exponentials = np.exp(shifted)
    normalizer = exponentials.sum(axis=-1, keepdims=True)
    chosen = np.take_along_axis(shifted, targets[..., None], axis=-1)[..., 0]
    loss = float((np.log(normalizer[..., 0]) - chosen).mean())
    gradient = exponentials / normalizer
    flat = gradient.reshape(-1, logits.shape[-1])
    flat[np.arange(targets.size), targets.reshape(-1)] -= 1.0
    gradient /= targets.size
    return loss, gradient


def _layer_norm_forward(x, gain, bias, epsilon):
    centered = x - x.mean(axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt((centered * centered).mean(axis=-1, keepdims=True) + epsilon)
    normalized = centered * inv_std
    return normalized * gain + bias, (normalized, inv_std, gain)


def _layer_norm_backward(dout, cache):
    normalized, inv_std, gain = cache
    reduce_axes = tuple(range(dout.ndim - 1))
    dgain = (dout * normalized).sum(axis=reduce_axes)
    dbias = dout.sum(axis=reduce_axes)
    dnormalized = dout * gain
    dx = inv_std * (dnormalized - dnormalized.mean(axis=-1, keepdims=True)
                    - normalized * (dnormalized * normalized).mean(axis=-1, keepdims=True))
    return dx, dgain, dbias


def layer_norm_forward(x, gain, bias, epsilon=1e-5):
    """Normalize the last axis, then apply learned gain and bias; return cache.

    Variance uses the population mean (division by D, not D-1). Epsilon is
    inside the square root. Gain and bias each have shape (D,).
    """
    x, gain, bias = (_float_array(value, name) for value, name in ((x, "x"), (gain, "gain"), (bias, "bias")))
    if x.ndim < 1 or gain.shape != (x.shape[-1],) or bias.shape != gain.shape:
        raise ValueError("gain and bias must match the last input axis")
    if isinstance(epsilon, (bool, np.bool_)) or not np.isscalar(epsilon) or not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be positive and finite")
    return _layer_norm_forward(x, gain, bias, epsilon)


def layer_norm_backward(dout, cache):
    """Return dX, dGain, dBias for the cache from layer_norm_forward."""
    dout = _float_array(dout, "dout")
    if dout.shape != cache[0].shape:
        raise ValueError("dout shape must match the layer normalization output")
    return _layer_norm_backward(dout, cache)


class Transformer:
    """One trainable post-norm encoder layer and one post-norm decoder layer."""

    def __init__(self, vocab_size=8, d_model=16, heads=2, d_ff=32, seed=0):
        self.vocab_size = _positive_integer(vocab_size, "vocab_size")
        self.d_model = _positive_integer(d_model, "d_model")
        self.heads = _positive_integer(heads, "heads")
        self.d_ff = _positive_integer(d_ff, "d_ff")
        if d_model < 2 or d_model % heads:
            raise ValueError("d_model must be at least two and divisible by heads")
        self.head_width = self.d_model // self.heads
        self.epsilon = 1e-5
        rng = np.random.default_rng(seed)
        self.parameters = {}

        def matrix(name, fan_in, fan_out):
            # Xavier uniform: bounds depend on both input and output widths.
            bound = math.sqrt(6.0 / (fan_in + fan_out))
            self.parameters[name] = rng.uniform(-bound, bound, (fan_in, fan_out))

        for name in ("source_embedding", "target_embedding"):
            self.parameters[name] = rng.normal(0.0, self.d_model ** -0.5, (self.vocab_size, self.d_model))
        for prefix in ("encoder.self", "decoder.self", "decoder.cross"):
            for projection in ("Wq", "Wk", "Wv", "Wo"):
                matrix(f"{prefix}.{projection}", self.d_model, self.d_model)
        for prefix in ("encoder.ff", "decoder.ff"):
            matrix(f"{prefix}.W1", self.d_model, self.d_ff)
            self.parameters[f"{prefix}.b1"] = np.zeros(self.d_ff)
            matrix(f"{prefix}.W2", self.d_ff, self.d_model)
            self.parameters[f"{prefix}.b2"] = np.zeros(self.d_model)
        for prefix in ("encoder.norm1", "encoder.norm2", "decoder.norm1", "decoder.norm2", "decoder.norm3"):
            self.parameters[f"{prefix}.gain"] = np.ones(self.d_model)
            self.parameters[f"{prefix}.bias"] = np.zeros(self.d_model)
        matrix("output.W", self.d_model, self.vocab_size)
        self.parameters["output.b"] = np.zeros(self.vocab_size)

    def _tokens(self, tokens, name):
        tokens = np.asarray(tokens)
        if tokens.ndim != 2 or tokens.size == 0 or tokens.dtype.kind not in "iu":
            raise ValueError(f"{name} must be a nonempty (batch,length) integer array")
        if (tokens < 0).any() or (tokens >= self.vocab_size).any():
            raise ValueError(f"{name} tokens must be in [0,vocab_size)")
        return tokens

    def _split_heads(self, x):
        b, length, _ = x.shape
        return x.reshape(b, length, self.heads, self.head_width).transpose(0, 2, 1, 3)

    def _join_heads(self, x):
        b, _, length, _ = x.shape
        return x.transpose(0, 2, 1, 3).reshape(b, length, self.d_model)

    def _multihead(self, query, memory, prefix, keep=None):
        p = self.parameters
        q = self._split_heads(query @ p[f"{prefix}.Wq"])
        k = self._split_heads(memory @ p[f"{prefix}.Wk"])
        v = self._split_heads(memory @ p[f"{prefix}.Wv"])
        heads, attention_cache = attention_forward(q, k, v, keep)
        joined = self._join_heads(heads)
        return joined @ p[f"{prefix}.Wo"], (query, memory, joined, attention_cache, prefix)

    def _multihead_backward(self, dout, cache, gradients):
        query, memory, joined, attention_cache, prefix = cache
        p = self.parameters
        gradients[f"{prefix}.Wo"] += joined.reshape(-1, self.d_model).T @ dout.reshape(-1, self.d_model)
        dq, dk, dv = attention_backward(self._split_heads(dout @ p[f"{prefix}.Wo"].T), attention_cache)
        dq, dk, dv = (self._join_heads(value) for value in (dq, dk, dv))
        for suffix, source, derivative in (("Wq", query, dq), ("Wk", memory, dk), ("Wv", memory, dv)):
            gradients[f"{prefix}.{suffix}"] += source.reshape(-1, self.d_model).T @ derivative.reshape(-1, self.d_model)
        dquery = dq @ p[f"{prefix}.Wq"].T
        dmemory = dk @ p[f"{prefix}.Wk"].T + dv @ p[f"{prefix}.Wv"].T
        return dquery, dmemory

    def _feedforward(self, x, prefix):
        p = self.parameters
        preactivation = x @ p[f"{prefix}.W1"] + p[f"{prefix}.b1"]
        hidden = np.maximum(preactivation, 0.0)
        return hidden @ p[f"{prefix}.W2"] + p[f"{prefix}.b2"], (x, preactivation, hidden, prefix)

    def _feedforward_backward(self, dout, cache, gradients):
        x, preactivation, hidden, prefix = cache
        p = self.parameters
        gradients[f"{prefix}.W2"] += hidden.reshape(-1, self.d_ff).T @ dout.reshape(-1, self.d_model)
        gradients[f"{prefix}.b2"] += dout.sum(axis=(0, 1))
        dpreactivation = (dout @ p[f"{prefix}.W2"].T) * (preactivation > 0.0)
        gradients[f"{prefix}.W1"] += x.reshape(-1, self.d_model).T @ dpreactivation.reshape(-1, self.d_ff)
        gradients[f"{prefix}.b1"] += dpreactivation.sum(axis=(0, 1))
        return dpreactivation @ p[f"{prefix}.W1"].T

    def _norm(self, x, prefix):
        return _layer_norm_forward(x, self.parameters[f"{prefix}.gain"], self.parameters[f"{prefix}.bias"], self.epsilon)

    @staticmethod
    def _norm_backward(dout, cache, prefix, gradients):
        dx, dgain, dbias = _layer_norm_backward(dout, cache)
        gradients[f"{prefix}.gain"] += dgain
        gradients[f"{prefix}.bias"] += dbias
        return dx

    def _forward(self, source, decoder):
        source = self._tokens(source, "source")
        decoder = self._tokens(decoder, "decoder")
        if source.shape[0] != decoder.shape[0]:
            raise ValueError("source and decoder batch sizes must match")
        scale = math.sqrt(self.d_model)
        enc0 = self.parameters["source_embedding"][source] * scale + sinusoidal_positions(source.shape[1], self.d_model)
        dec0 = self.parameters["target_embedding"][decoder] * scale + sinusoidal_positions(decoder.shape[1], self.d_model)
        # Encoder: x -> LN(x + self_attention(x)) -> LN(x + FFN(x)).
        sub, ea = self._multihead(enc0, enc0, "encoder.self")
        enc1, en1 = self._norm(enc0 + sub, "encoder.norm1")
        sub, ef = self._feedforward(enc1, "encoder.ff")
        memory, en2 = self._norm(enc1 + sub, "encoder.norm2")
        # Decoder: masked self-attention, cross-attention, and feed-forward.
        causal = np.tril(np.ones((decoder.shape[1], decoder.shape[1]), dtype=bool))
        sub, da = self._multihead(dec0, dec0, "decoder.self", causal)
        dec1, dn1 = self._norm(dec0 + sub, "decoder.norm1")
        sub, ca = self._multihead(dec1, memory, "decoder.cross")
        dec2, dn2 = self._norm(dec1 + sub, "decoder.norm2")
        sub, df = self._feedforward(dec2, "decoder.ff")
        dec3, dn3 = self._norm(dec2 + sub, "decoder.norm3")
        logits = dec3 @ self.parameters["output.W"] + self.parameters["output.b"]
        cache = (source, decoder, ea, en1, ef, en2, da, dn1, ca, dn2, df, dn3, dec3)
        return logits, cache

    def forward(self, source, decoder):
        """Return (B,T,V) logits; decoder contains BOS and preceding target tokens."""
        return self._forward(source, decoder)[0]

    def loss_and_grad(self, source, decoder, targets):
        """Return mean token cross-entropy and all parameter derivatives.

        Residual branches add derivatives. Self-attention contributes through
        both its query path and its key/value path. Cross-attention sends the
        key/value derivatives back into the encoder. Repeated token occurrences
        accumulate in their embedding rows using np.add.at (not assignment).
        """
        logits, cache = self._forward(source, decoder)
        loss, dlogits = token_cross_entropy(logits, targets)
        source, decoder, ea, en1, ef, en2, da, dn1, ca, dn2, df, dn3, dec3 = cache
        gradients = {name: np.zeros_like(value) for name, value in self.parameters.items()}
        gradients["output.W"] = dec3.reshape(-1, self.d_model).T @ dlogits.reshape(-1, self.vocab_size)
        gradients["output.b"] = dlogits.sum(axis=(0, 1))
        d = dlogits @ self.parameters["output.W"].T
        d = self._norm_backward(d, dn3, "decoder.norm3", gradients)
        d = d + self._feedforward_backward(d, df, gradients)
        d = self._norm_backward(d, dn2, "decoder.norm2", gradients)
        dquery, dmemory = self._multihead_backward(d, ca, gradients)
        d = d + dquery
        d = self._norm_backward(d, dn1, "decoder.norm1", gradients)
        dquery, dkeyvalue = self._multihead_backward(d, da, gradients)
        d = d + dquery + dkeyvalue
        np.add.at(gradients["target_embedding"], decoder, d * math.sqrt(self.d_model))
        e = self._norm_backward(dmemory, en2, "encoder.norm2", gradients)
        e = e + self._feedforward_backward(e, ef, gradients)
        e = self._norm_backward(e, en1, "encoder.norm1", gradients)
        dquery, dkeyvalue = self._multihead_backward(e, ea, gradients)
        e = e + dquery + dkeyvalue
        np.add.at(gradients["source_embedding"], source, e * math.sqrt(self.d_model))
        return loss, gradients

    def greedy(self, source, bos_id, length):
        """Generate exactly length tokens per source, returning (B,length).

        Recomputing the encoder and prefix is deliberately simple, not efficient.
        No target labels enter this loop. There is no EOS or padding convention.
        """
        source = self._tokens(source, "source")
        length = _positive_integer(length, "length")
        if isinstance(bos_id, (bool, np.bool_)) or not isinstance(bos_id, (int, np.integer)) or not 0 <= bos_id < self.vocab_size:
            raise ValueError("bos_id must be an integer vocabulary index")
        prefix = np.full((source.shape[0], 1), bos_id, dtype=np.int64)
        for _ in range(length):
            next_token = self.forward(source, prefix)[:, -1].argmax(axis=-1)
            prefix = np.concatenate((prefix, next_token[:, None]), axis=1)
        return prefix[:, 1:]
