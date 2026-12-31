"""
translate.py -- Decode a test set with a trained checkpoint and score it with
sacrebleu (Chapter 23).

    # greedy, the whole test set, BLEU
    python code/wmt14/translate.py --ckpt code/wmt14/runs/multi30k/averaged.pt --mode greedy
    # beam search, paper settings (beam 4, alpha 0.6, max length = input + 50)
    python code/wmt14/translate.py --ckpt code/wmt14/runs/multi30k/averaged.pt --mode beam
    # one sentence
    python code/wmt14/translate.py --ckpt ... --sentence "A man is riding a horse."
    # cross-attention heatmap of test sentence 12
    python code/wmt14/translate.py --ckpt ... --attn_fig tutorial/figures/wmt14_cross_attention.png --attn_index 12

Scores are sacrebleu corpus BLEU on DETOKENIZED text with the default '13a'
tokenization, which is what WMT and the paper's numbers are comparable to.
"""

import argparse
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from transformer import beam_search, make_pad_mask, make_tgt_mask  # noqa: E402
from prepare_data import BOS, EOS, PAD, load_spm, read_lines  # noqa: E402
from train_translation import (build_model, corpus_bleu, greedy_translate,  # noqa: E402
                               ids_to_text, load_checkpoint)


def load_model(ckpt_path, device="cpu"):
    ck = load_checkpoint(ckpt_path, device)
    model = build_model(ck["cfg"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck


@torch.no_grad()
def beam_translate(model, sp, src_ids, device="cpu", beam_size=4, alpha=0.6, extra_len=50):
    """`beam_search` in code/transformer.py handles one sentence; loop over them."""
    hyps = []
    for s in src_ids:
        src = torch.tensor([s], dtype=torch.long, device=device)        # (1, S)
        max_len = min(len(s) + extra_len, model.cfg.max_len)             # paper Sec 6.1
        ys = beam_search(model, src, max_len, BOS, EOS, beam_size=beam_size, alpha=alpha)
        hyps.append(ids_to_text(sp, ys.tolist()))
    return hyps


@torch.no_grad()
def cross_attention(model, sp, sentence, device="cpu", layer=-1):
    """Greedy-translate one sentence, then re-run the decoder on its own output
    to read the encoder-decoder attention of `layer` (averaged over heads).
    Returns (src_pieces, out_pieces, attn (T, S))."""
    src_ids = sp.encode(sentence)
    src = torch.tensor([src_ids], dtype=torch.long, device=device)
    hyp = greedy_translate(model, sp, [src_ids], device)[0]
    out_ids = sp.encode(hyp)
    tgt_in = torch.tensor([[BOS] + out_ids], dtype=torch.long, device=device)
    model.eval()
    model(src, tgt_in)                                   # fills .attn in every MHA
    attn = model.decoder.layers[layer].cross_attn.attn[0].mean(0)   # (T, S)
    src_pieces = sp.encode(sentence, out_type=str)
    out_pieces = sp.encode(hyp, out_type=str) + ["</s>"]
    return src_pieces, out_pieces, attn.cpu(), hyp


def plot_attention(src_pieces, out_pieces, attn, path, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(0.45 * len(src_pieces) + 2, 0.4 * len(out_pieces) + 1.5))
    im = ax.imshow(attn.numpy(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(src_pieces))); ax.set_xticklabels(src_pieces, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(out_pieces))); ax.set_yticklabels(out_pieces, fontsize=8)
    ax.set_xlabel("source pieces (English)"); ax.set_ylabel("output step (German piece predicted next)")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="attention weight")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f"figure -> {path}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default=None, help="default: the data dir the checkpoint was trained on")
    ap.add_argument("--split", default="test", choices=["valid", "test"])
    ap.add_argument("--mode", default="greedy", choices=["greedy", "beam"])
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=0.6)
    ap.add_argument("--n", type=int, default=None, help="only the first n sentences")
    ap.add_argument("--max_tokens", type=int, default=4096, help="batch budget for greedy")
    ap.add_argument("--out", default=None, help="write hypotheses here (one per line)")
    ap.add_argument("--show", type=int, default=0, help="print this many examples")
    ap.add_argument("--sentence", default=None, help="translate one sentence and exit")
    ap.add_argument("--attn_fig", default=None, help="save a cross-attention heatmap")
    ap.add_argument("--attn_index", type=int, default=0, help="which test sentence to plot")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)

    model, ck = load_model(args.ckpt, args.device)
    data_dir = Path(args.data) if args.data else Path(ck["args"]["data"])
    sp = load_spm(data_dir / "spm.model")
    print(f"checkpoint {args.ckpt}: step {ck.get('step')}, "
          f"{'averaged from ' + str(ck['averaged_from']) if 'averaged_from' in ck else 'single'}")

    if args.sentence:
        g = greedy_translate(model, sp, [sp.encode(args.sentence)], args.device)[0]
        b = beam_translate(model, sp, [sp.encode(args.sentence)], args.device, args.beam, args.alpha)[0]
        print(f"src   : {args.sentence}\ngreedy: {g}\nbeam  : {b}")
        return

    if args.attn_fig:
        src_lines = read_lines(data_dir / f"{args.split}.en")
        ref_lines = read_lines(data_dir / f"{args.split}.de")
        sent = src_lines[args.attn_index]
        sp_, op_, attn, hyp = cross_attention(model, sp, sent, args.device)
        print(f"src: {sent}\nhyp: {hyp}\nref: {ref_lines[args.attn_index]}")
        plot_attention(sp_, op_, attn, args.attn_fig,
                       f"last decoder layer, cross-attention averaged over heads\nhyp: {hyp}")
        return

    data = torch.load(data_dir / f"{args.split}.pt")
    src_lines = read_lines(data_dir / f"{args.split}.en")
    refs = read_lines(data_dir / f"{args.split}.de")
    n = args.n or len(refs)
    src_ids, src_lines, refs = data["src"][:n], src_lines[:n], refs[:n]

    t0 = time.time()
    if args.mode == "greedy":
        hyps = greedy_translate(model, sp, src_ids, args.device, args.max_tokens)
    else:
        hyps = beam_translate(model, sp, src_ids, args.device, args.beam, args.alpha)
    dt = time.time() - t0
    bleu = corpus_bleu(hyps, refs)
    desc = "greedy" if args.mode == "greedy" else f"beam {args.beam}, alpha {args.alpha}"
    print(f"{args.split}: {n} sentences, {desc}: {dt:.1f}s ({n / dt:.1f} sent/s)")
    print(f"BLEU (sacrebleu, 13a, detokenized) = {bleu:.2f}")

    # The trap: BLEU on subword pieces is a different, incomparable number.
    import sacrebleu
    piece = lambda lines: [" ".join(sp.encode(x, out_type=str)) for x in lines]
    # force=True silences sacrebleu's "looks tokenized" warning: these lines ARE tokenized, on purpose
    bleu_pieces = sacrebleu.corpus_bleu(piece(hyps), [piece(refs)], tokenize="none", force=True).score
    print(f"BLEU on SentencePiece pieces (tokenize='none') = {bleu_pieces:.2f}  <- not comparable")

    if args.out:
        Path(args.out).write_text("\n".join(hyps) + "\n", encoding="utf-8")
        print(f"hypotheses -> {args.out}")
    for i in range(min(args.show, n)):
        s_bleu = sacrebleu.sentence_bleu(hyps[i], [refs[i]]).score
        print(f"[{i}] src: {src_lines[i]}\n    hyp: {hyps[i]}\n    ref: {refs[i]}   (sentence BLEU {s_bleu:.1f})")
    return bleu, hyps


if __name__ == "__main__":
    main()
