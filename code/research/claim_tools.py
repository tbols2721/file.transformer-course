"""Chapter 54 tools: pull abstracts from the paper library, split them into
sentences, and lint any text for the habits that make research writing weak.

    python code/research/claim_tools.py abstracts            # the 10 library abstracts, numbered
    python code/research/claim_tools.py lint FILE [FILE...]  # forbidden words, hedges, numbers
    python code/research/claim_tools.py compare              # Ch54 Do experiment (library vs our reports)

CPU only, standard library plus the `pdftotext` binary (poppler-utils).
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# The ten abstracts Chapter 54.1 classifies: (label, pdf, first words, last words).
# The markers make extraction exact and checkable; order matters (the chapter's table uses it).
LIBRARY = [
    ("Vaswani 2017 (Transformer)", "paper/attention_is_all_you_need_1706.03762.pdf",
     "The dominant sequence transduction", "large and limited training data."),
    ("Kaplan 2020 (scaling laws)", "paper/03_pretraining_and_scaling/kaplan_scaling_laws_2001.08361.pdf",
     "We study empirical scaling laws", "significantly before convergence."),
    ("Hoffmann 2022 (Chinchilla)", "paper/03_pretraining_and_scaling/hoffmann_chinchilla_2203.15556.pdf",
     "We investigate the optimal model size", "7% improvement over Gopher."),
    ("Dao 2022 (FlashAttention)", "paper/05_efficiency_and_systems/dao_flashattention_2205.14135.pdf",
     "Transformers are slow and memory-hungry", "63.1% accuracy)."),
    ("Hu 2021 (LoRA)", "paper/04_post_training_and_reasoning/hu_lora_2106.09685.pdf",
     "An important paradigm of natural language", "https://github.com/microsoft/LoRA."),
    ("Rafailov 2023 (DPO)", "paper/04_post_training_and_reasoning/rafailov_dpo_2305.18290.pdf",
     "While large-scale unsupervised language models", "simpler to implement and train."),
    ("Goyal 2017 (large-batch SGD)", "paper/03_pretraining_and_scaling/goyal_linear_scaling_rule_1706.02677.pdf",
     "Deep learning thrives with large", "data with high efficiency."),
    ("Rajbhandari 2019 (ZeRO)", "paper/05_efficiency_and_systems/rajbhandari_zero_1910.02054.pdf",
     "Large deep learning models offer", "record breaking accuracy."),
    ("Xiong 2020 (Pre-LN)", "paper/02_architecture/xiong_on_layer_normalization_2002.04745.pdf",
     "The Transformer is widely used", "wide range of applications."),
    ("Olsson 2022 (induction heads)", "paper/06_interpretability/olsson_induction_heads_2209.11895.pdf",
     "“Induction heads”", "we present correlational evidence."),
]

# Words that assert without evidence. "significant(ly)" is allowed only next to a test.
FORBIDDEN = [
    "clearly", "obviously", "trivially", "of course", "it is well known",
    "significantly", "significant", "dramatically", "drastically", "massive", "massively",
    "huge", "novel", "groundbreaking", "state-of-the-art", "superior",
    "proves", "prove", "always", "never", "revolutionary", "powerful", "simply",
]
TEST_WORDS = ["p <", "p<", "p =", "t-test", "bootstrap", "confidence interval", "95%", "standard error", "± "]
HEDGES = [
    "we observe", "we find", "consistent with", "suggests", "suggest", "at this scale",
    "in our setting", "in our experiments", "may", "might", "approximately", "about",
    "within", "up to", "on average", "we hypothesize", "we conjecture", "we did not",
    "limited to", "only",
]
NUMBER = re.compile(r"(?<![A-Za-z0-9.,_/-])[-+]?\d[\d,]*(?:\.\d+)?(?:\s?[%×xX]|\s?(?:B|M|K|k|GB|TB|TFLOPS|ms|s|h|min)\b)?")

ABBREV = re.compile(r"\b(e\.g|i\.e|et al|vs|seq|cf|Fig|Eq|approx|resp)\.$", re.IGNORECASE)


def pdf_text(pdf: Path, last_page: int = 2) -> str:
    out = subprocess.run(["pdftotext", "-l", str(last_page), str(pdf), "-"],
                         check=True, capture_output=True, text=True)
    return out.stdout


def _flat(text: str) -> str:
    text = re.sub(r"-\n(?=[a-z])", "-", text)   # keep hyphens split across lines
    return re.sub(r"\s+", " ", text)


def extract_abstract(pdf: Path, first: str, last: str) -> str:
    """Return the text from `first` to `last` (inclusive) on the PDF's first two pages."""
    flat = _flat(pdf_text(pdf))
    i = flat.find(first)
    j = flat.find(last, i)
    if i < 0 or j < 0:
        raise ValueError(f"abstract markers not found in {pdf}")
    return flat[i:j + len(last)].strip()


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z(\"“0-9])", text)
    merged: list[str] = []
    for p in parts:
        if merged and ABBREV.search(merged[-1]):
            merged[-1] = merged[-1] + " " + p
        else:
            merged.append(p)
    return [m.strip() for m in merged if m.strip()]


@dataclass
class Lint:
    words: int
    numbers: int
    forbidden: list[str]
    hedges: list[str]
    tested: bool

    @property
    def numbers_per_100(self) -> float:
        return 100.0 * self.numbers / max(self.words, 1)

    @property
    def forbidden_per_100(self) -> float:
        return 100.0 * len(self.forbidden) / max(self.words, 1)

    @property
    def hedges_per_100(self) -> float:
        return 100.0 * len(self.hedges) / max(self.words, 1)


def _find(words: list[str], text: str) -> list[str]:
    low = text.lower()
    hits = []
    for w in words:
        hits += [w] * len(re.findall(r"(?<![a-z])" + re.escape(w) + r"(?![a-z])", low))
    return hits


def lint(text: str) -> Lint:
    # Strip fenced code and URLs: numbers in commands are not claims.
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"https?://\S+", " ", text)
    words = len(re.findall(r"[A-Za-z][A-Za-z'-]*", text))
    numbers = len(NUMBER.findall(text))
    forb = _find(FORBIDDEN, text)
    # "significant" next to a statistical test is fine: drop it from the hits.
    tested = any(t in text.lower() for t in TEST_WORDS)
    if tested:
        forb = [f for f in forb if not f.startswith("significant")]
    return Lint(words, numbers, forb, _find(HEDGES, text), tested)


def cmd_abstracts(args) -> None:
    for name, rel, first, last in LIBRARY:
        text = extract_abstract(ROOT / rel, first, last)
        sents = split_sentences(text)
        print(f"## {name}  [{rel}]  {len(text.split())} words, {len(sents)} sentences")
        for i, s in enumerate(sents, 1):
            print(f"  S{i}: {s}")
        print()


def report(label: str, lt: Lint) -> str:
    return (f"{label:<34} words={lt.words:5d} numbers/100w={lt.numbers_per_100:5.2f} "
            f"forbidden/100w={lt.forbidden_per_100:4.2f} hedges/100w={lt.hedges_per_100:4.2f} "
            f"forbidden={sorted(set(lt.forbidden))}")


def cmd_lint(args) -> None:
    for f in args.files:
        lt = lint(Path(f).read_text(encoding="utf-8", errors="replace"))
        print(report(Path(f).name, lt))


def _aggregate(texts: list[str]) -> Lint:
    lts = [lint(t) for t in texts]
    return Lint(sum(l.words for l in lts), sum(l.numbers for l in lts),
                sum((l.forbidden for l in lts), []), sum((l.hedges for l in lts), []),
                any(l.tested for l in lts))


def cmd_compare(args) -> None:
    """Ch54 Do experiment: claim hygiene of 10 published abstracts vs N of this
    repo's own delivery reports (prose only), per 100 words."""
    lib = [extract_abstract(ROOT / rel, a, z) for _, rel, a, z in LIBRARY]
    reports = sorted((ROOT / "runs").glob(args.glob))
    ours = []
    for r in reports:
        text = r.read_text(encoding="utf-8", errors="replace")
        ours.append(text)
    print(f"library abstracts: {len(lib)}   our texts ({args.glob}): {len(ours)}")
    a, b = _aggregate(lib), _aggregate(ours)
    print(report("library abstracts (pooled)", a))
    print(report(f"our texts (pooled)", b))
    for (label, *_), t in zip(LIBRARY, lib):
        lt = lint(t)
        print(f"  {label:<32} words={lt.words:4d} numbers={lt.numbers:3d} hedges={len(lt.hedges)} forbidden={lt.forbidden}")
    n_with = sum(1 for t in lib if lint(t).forbidden)
    print(f"library abstracts containing >=1 forbidden word: {n_with}/{len(lib)}")
    print("per-text forbidden/100w, library:", " ".join(f"{lint(t).forbidden_per_100:.2f}" for t in lib))
    print("per-text forbidden/100w, ours:   ", " ".join(f"{lint(t).forbidden_per_100:.2f}" for t in ours))
    print("most common forbidden, library:", _top(a.forbidden))
    print("most common forbidden, ours:   ", _top(b.forbidden))


def _top(hits: list[str], k: int = 5) -> str:
    counts: dict[str, int] = {}
    for h in hits:
        counts[h] = counts.get(h, 0) + 1
    return ", ".join(f"{w}={n}" for w, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:k]) or "none"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("abstracts", help="print the 10 library abstracts as numbered sentences")
    pl = sub.add_parser("lint", help="lint markdown/text files")
    pl.add_argument("files", nargs="+")
    pc = sub.add_parser("compare", help="library abstracts vs our reports")
    pc.add_argument("--glob", default="*/REPORT.md", help="glob under runs/ (default */REPORT.md)")
    args = p.parse_args(argv)
    {"abstracts": cmd_abstracts, "lint": cmd_lint, "compare": cmd_compare}[args.cmd](args)


if __name__ == "__main__":
    main(sys.argv[1:])
