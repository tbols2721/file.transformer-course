"""retrieve.py -- find the notes most related to a question, in pure Python.

The method is TF-IDF with cosine similarity, written with dictionaries and
``math`` only, so every number can be printed and checked by hand:

    tf(word, text)   = how many times the word occurs in the text
    idf(word)        = ln((N + 1) / (df + 1)) + 1     N texts, df of them contain the word
    weight           = tf * idf
    score(q, text)   = cosine of the angle between the two weight vectors

Importing this module has no side effects.
"""
from __future__ import annotations

import math
import re
from collections import Counter

STOP_WORDS = frozenset("""a an and are as at be by do does for from how i in is it of on or that the this to
was what when where which why with you my me""".split())
WORD = re.compile(r"[a-z0-9]+")


def tokens(text: str) -> list[str]:
    """Lower-case words and numbers, without the stop words."""
    return [w for w in WORD.findall(text.lower()) if w not in STOP_WORDS]


def document_frequency(texts: list[str]) -> Counter:
    """For each word, the number of texts that contain it at least once."""
    df = Counter()
    for text in texts:
        df.update(set(tokens(text)))
    return df


def idf(word: str, df: Counter, n_texts: int) -> float:
    return math.log((n_texts + 1) / (df.get(word, 0) + 1)) + 1.0


def vector(text: str, df: Counter, n_texts: int) -> dict[str, float]:
    """word -> tf * idf for one text."""
    counts = Counter(tokens(text))
    return {word: tf * idf(word, df, n_texts) for word, tf in counts.items()}


def norm(vec: dict[str, float]) -> float:
    return math.sqrt(sum(value * value for value in vec.values()))


def cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(value * b[word] for word, value in a.items() if word in b)
    return dot / (norm(a) * norm(b))


def rank(question: str, notes: list[dict], top_k: int = 2, min_score: float = 0.05) -> list[dict]:
    """Return up to top_k notes as {note, score}, best first, dropping scores below min_score.

    Each note is a dict with at least "title" and "text". Ties keep the input order.
    """
    texts = [f"{note.get('title', '')} {note['text']}" for note in notes]
    df = document_frequency(texts)
    q_vec = vector(question, df, len(texts))
    scored = [{"note": note, "score": cosine(q_vec, vector(text, df, len(texts)))}
              for note, text in zip(notes, texts)]
    scored.sort(key=lambda row: -row["score"])
    return [row for row in scored[:top_k] if row["score"] >= min_score]


def explain(question: str, notes: list[dict]) -> list[str]:
    """Lines that show every number behind rank(), for the lesson."""
    texts = [f"{note.get('title', '')} {note['text']}" for note in notes]
    n = len(texts)
    df = document_frequency(texts)
    q_tokens = tokens(question)
    lines = [f"question tokens: {q_tokens}", f"N = {n} notes"]
    for word in dict.fromkeys(q_tokens):
        lines.append(f"  idf({word!r}) = ln(({n}+1)/({df.get(word, 0)}+1)) + 1 ≈ {idf(word, df, n):.4f}"
                     f"   (in {df.get(word, 0)} of {n} notes)")
    q_vec = vector(question, df, n)
    lines.append(f"|question vector| ≈ {norm(q_vec):.4f}")
    lines.append("Displayed values are rounded to four decimal places; calculations use full precision.")
    for note, text in zip(notes, texts):
        d_vec = vector(text, df, n)
        shared = sorted(set(q_vec) & set(d_vec))
        dot = sum(q_vec[w] * d_vec[w] for w in shared)
        lines.append(f"  {note['title'][:28]:<28} shared={shared} dot={dot:.4f} |d|={norm(d_vec):.4f} "
                     f"cosine={cosine(q_vec, d_vec):.4f}")
        if shared:
            example = shared[0]
            lines.append(f"    ln(({n}+1)/({df[example]}+1)) ≈ {math.log((n+1)/(df[example]+1)):.4f}")
            q_counts, d_counts = Counter(q_tokens), Counter(tokens(text))
            for word in shared:
                weight = idf(word, df, n)
                lines.append(f"    {word}: q weight ≈ {q_counts[word]} × {weight:.4f} ≈ {q_vec[word]:.4f}; "
                             f"d weight ≈ {d_counts[word]} × {weight:.4f} ≈ {d_vec[word]:.4f}")
            products = " + ".join(f"{q_vec[w]:.4f} × {d_vec[w]:.4f}" for w in shared)
            lines.append(f"    dot ≈ {products} ≈ {dot:.4f}")
            for label, vec in (("q", q_vec), ("d", d_vec)):
                squares = " + ".join(f"{v:.4f}²" for v in vec.values())
                lines.append(f"    |{label}| ≈ sqrt({squares}) ≈ sqrt({sum(v*v for v in vec.values()):.4f}) ≈ {norm(vec):.4f}")
            lines.append(f"    cosine ≈ {dot:.4f} / ({norm(q_vec):.4f} × {norm(d_vec):.4f}) ≈ {cosine(q_vec, d_vec):.4f}")
    return lines
