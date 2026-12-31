"""
04_use_pretrained.py -- Using real, pretrained Transformers with Hugging Face.

The three families that grew out of the paper, one example each:

  1. Encoder-decoder (the paper's exact shape): MarianMT English->German,
     the very task of the paper's Table 2.
  2. Encoder-only (BERT family): fill in a masked word.
  3. Decoder-only (GPT family): generate text -- and do it by hand, one
     token at a time, to show that `generate()` is just the loop from
     tutorial chapter 10.8 (and the lab, chapter 9 step 11).

Requires:  pip install transformers sentencepiece sacremoses
First run downloads ~1 GB of weights into ~/.cache/huggingface.

Run:
    python code/04_use_pretrained.py
"""

import torch
from transformers import (AutoModelForCausalLM, AutoModelForMaskedLM,
                          AutoModelForSeq2SeqLM, AutoTokenizer)

torch.manual_seed(0)


def banner(title):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


def encoder_decoder_translation():
    banner("1. Encoder-decoder: English -> German (Helsinki-NLP/opus-mt-en-de)")
    name = "Helsinki-NLP/opus-mt-en-de"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSeq2SeqLM.from_pretrained(name).eval()
    c = model.config
    print(f"layers enc/dec={c.encoder_layers}/{c.decoder_layers}  d_model={c.d_model}  "
          f"heads={c.encoder_attention_heads}  d_ff={c.encoder_ffn_dim}  "
          f"vocab={c.vocab_size}  -> essentially the paper's base config")

    sentences = ["The cat sat on the mat.",
                 "Attention is all you need.",
                 "The agreement on the European Economic Area was signed in August 1992."]
    batch = tok(sentences, return_tensors="pt", padding=True)
    print("subword tokens of sentence 3:", tok.convert_ids_to_tokens(batch.input_ids[2])[:20])
    # num_beams=4 mirrors the paper's beam size (Sec 6.1)
    out = model.generate(**batch, num_beams=4, max_length=128)
    for s, t in zip(sentences, tok.batch_decode(out, skip_special_tokens=True)):
        print(f"  EN: {s}\n  DE: {t}")


def encoder_only_fill_mask():
    banner("2. Encoder-only: masked word prediction (distilbert-base-uncased)")
    name = "distilbert-base-uncased"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForMaskedLM.from_pretrained(name).eval()
    text = f"Paris is the {tok.mask_token} of France, and Berlin is the capital of Germany."
    enc = tok(text, return_tensors="pt")
    with torch.no_grad():
        logits = model(**enc).logits
    pos = (enc.input_ids[0] == tok.mask_token_id).nonzero().item()
    probs = logits[0, pos].softmax(-1)
    top = probs.topk(5)
    print(text)
    for p, i in zip(top.values, top.indices):
        print(f"  {tok.decode(i):>12s}  {p:.3f}")
    print("The encoder sees the words on BOTH sides of the blank (no causal mask).")


def decoder_only_generation():
    banner("3. Decoder-only: next-token prediction (gpt2)")
    name = "gpt2"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, attn_implementation="eager").eval()
    prompt = "The Transformer is a neural network architecture that"
    ids = tok(prompt, return_tensors="pt").input_ids

    # (a) Look at the next-token distribution directly
    with torch.no_grad():
        out = model(ids, output_attentions=True)
    probs = out.logits[0, -1].softmax(-1)
    top = probs.topk(5)
    print(f"prompt: {prompt!r}\nmost likely next tokens:")
    for p, i in zip(top.values, top.indices):
        print(f"  {tok.decode(i)!r:>14s}  {p:.3f}")
    a = out.attentions  # tuple: one (B, H, T, T) tensor per layer
    print(f"attention tensors: {len(a)} layers x {tuple(a[0].shape)} (B, heads, T, T)")
    print("upper triangle of layer-0 head-0 is all zero (causal mask):",
          bool(torch.triu(a[0][0, 0], diagonal=1).abs().max() == 0))

    # (b) Generate by hand: the autoregressive loop, greedy, with a KV cache
    gen, past = ids, None
    with torch.no_grad():
        for _ in range(25):
            o = model(gen[:, -1:] if past is not None else gen,
                      past_key_values=past, use_cache=True)
            past = o.past_key_values           # cached K,V of earlier tokens
            nxt = o.logits[:, -1].argmax(-1, keepdim=True)
            gen = torch.cat([gen, nxt], dim=1)
    print("\nhand-written greedy loop:\n  " + tok.decode(gen[0]))

    # (c) The library version, with sampling instead of greedy
    out = model.generate(ids, max_new_tokens=25, do_sample=True, temperature=0.8,
                         top_p=0.95, pad_token_id=tok.eos_token_id)
    print("model.generate(do_sample=True):\n  " + tok.decode(out[0]))


if __name__ == "__main__":
    encoder_decoder_translation()
    encoder_only_fill_mask()
    decoder_only_generation()
