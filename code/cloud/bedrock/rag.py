"""rag.py -- retrieval-augmented generation on a corpus small enough to check by hand.

The four steps, each a function you can call alone:

1. ``chunk_words()``     split a document into overlapping windows of words;
2. ``Vocabulary`` and ``embed()``  turn a text into a vector of word counts;
3. ``cosine()``          compare two vectors by the angle between them;
4. ``top_k()``           keep the k chunks most similar to the question.

The "embedding" here is a bag of words: one dimension per vocabulary word, the
value is how often the word occurs. It is a teaching stand-in. A real embedding
model (a neural network) returns a dense vector that also places words with
similar MEANINGS near each other; the retrieval arithmetic after that point --
cosine similarity and top-k -- is exactly the same.

``Index`` puts the steps together. ``as_retrieve_response()`` formats local
results in the shape of the Bedrock Knowledge Bases ``Retrieve`` response, so a
program can switch between this toy index and a real knowledge base.

Importing this module has no side effects.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CORPUS_DIR = HERE / "corpus"
WORD = re.compile(r"[a-z0-9]+")

# Words that carry no topic. Dropping them stops "the" and "is" from making
# every pair of texts look alike.
STOP_WORDS = frozenset("a an and are as at be by can do does for from how i if in is it of on or our "
                       "that the to we what when which with you your".split())


def words(text: str) -> list[str]:
    """Lower-case the text and return its words (letters and digits only)."""
    return WORD.findall(text.lower())


def content_words(text: str) -> list[str]:
    """``words()`` without the stop words."""
    return [w for w in words(text) if w not in STOP_WORDS]


# -------------------------------------------------------------------- chunks
@dataclass(frozen=True)
class Chunk:
    doc: str           # file name of the source document
    index: int         # position of the chunk inside its document, from 0
    text: str

    @property
    def chunk_id(self) -> str:
        return f"{self.doc}#{self.index}"


def chunk_words(text: str, size: int, overlap: int) -> list[str]:
    """Windows of ``size`` words; consecutive windows share ``overlap`` words.

    The window start moves by ``size - overlap`` words each step. The last
    window may be shorter. Example: 10 words, size 4, overlap 1 -> starts 0, 3, 6, 9.
    """
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("need size > 0 and 0 <= overlap < size")
    tokens = text.split()
    step = size - overlap
    chunks = []
    for start in range(0, len(tokens), step):
        chunks.append(" ".join(tokens[start:start + size]))
        if start + size >= len(tokens):
            break
    return chunks


def load_corpus(folder: Path = CORPUS_DIR) -> dict[str, str]:
    """Read every ``*.txt`` file in the folder: {file name: text}, sorted by name."""
    return {p.name: p.read_text().strip() for p in sorted(Path(folder).glob("*.txt"))}


def make_chunks(corpus: dict[str, str], size: int = 24, overlap: int = 6) -> list[Chunk]:
    return [Chunk(doc, i, text) for doc, body in corpus.items()
            for i, text in enumerate(chunk_words(body, size, overlap))]


# ---------------------------------------------------------------- embeddings
class Vocabulary:
    """A fixed, sorted list of words; position in the list = vector dimension."""

    def __init__(self, texts: list[str]):
        self.words = sorted({w for t in texts for w in content_words(t)})
        self.index = {w: i for i, w in enumerate(self.words)}

    def __len__(self) -> int:
        return len(self.words)


def embed(text: str, vocab: Vocabulary) -> np.ndarray:
    """Count vector of the text.  Returns shape (V,), V = len(vocab).

    Words that are not in the vocabulary are ignored: this embedder cannot
    represent a word it has never seen.
    """
    v = np.zeros(len(vocab))                                   # (V,)
    for w in content_words(text):
        if w in vocab.index:
            v[vocab.index[w]] += 1.0
    return v


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """cos(angle between a and b) = a . b / (|a| |b|); 0.0 if either vector is all zeros."""
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(a @ b) / (na * nb)


def top_k(scores: list[float], k: int) -> list[int]:
    """Indices of the k largest scores, best first; ties keep the earlier index."""
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    return order[:k]


# --------------------------------------------------------------------- index
@dataclass
class Hit:
    chunk: Chunk
    score: float


class Index:
    """Chunks, their vectors, and search. Built once; searched many times."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.vocab = Vocabulary([c.text for c in chunks])
        self.matrix = np.stack([embed(c.text, self.vocab) for c in chunks])      # (N, V)
        norms = np.linalg.norm(self.matrix, axis=1, keepdims=True)                # (N, 1)
        self.unit = np.divide(self.matrix, norms, out=np.zeros_like(self.matrix), where=norms > 0)

    @classmethod
    def from_folder(cls, folder: Path = CORPUS_DIR, size: int = 24, overlap: int = 6) -> "Index":
        return cls(make_chunks(load_corpus(folder), size, overlap))

    def scores(self, query: str) -> np.ndarray:
        """Cosine similarity of the query with every chunk.  Returns (N,)."""
        q = embed(query, self.vocab)                                              # (V,)
        norm = np.linalg.norm(q)
        if norm == 0:
            return np.zeros(len(self.chunks))
        return self.unit @ (q / norm)                                             # (N,)

    def search(self, query: str, k: int = 3, min_score: float = 0.0) -> list[Hit]:
        scores = self.scores(query)
        return [Hit(self.chunks[i], float(scores[i])) for i in top_k(list(scores), k)
                if scores[i] > min_score]


def as_retrieve_response(hits: list[Hit], bucket: str = "example-notes-bucket") -> dict:
    """Local hits in the shape of a Knowledge Bases ``Retrieve`` response."""
    return {"retrievalResults": [
        {"content": {"text": h.chunk.text, "type": "TEXT"},
         "location": {"type": "S3", "s3Location": {"uri": f"s3://{bucket}/{h.chunk.doc}"}},
         "score": round(h.score, 6),
         "metadata": {"chunk": h.chunk.chunk_id}}
        for h in hits]}


def retrieve_request(knowledge_base_id: str, query: str, k: int = 3) -> dict:
    """Keyword arguments for ``bedrock-agent-runtime`` ``retrieve``."""
    return {"knowledgeBaseId": knowledge_base_id, "retrievalQuery": {"text": query},
            "retrievalConfiguration": {"vectorSearchConfiguration": {"numberOfResults": k}}}


def retrieve_and_generate_request(knowledge_base_id: str, model_arn: str, question: str) -> dict:
    """Keyword arguments for ``bedrock-agent-runtime`` ``retrieve_and_generate``."""
    return {"input": {"text": question},
            "retrieveAndGenerateConfiguration": {
                "type": "KNOWLEDGE_BASE",
                "knowledgeBaseConfiguration": {"knowledgeBaseId": knowledge_base_id, "modelArn": model_arn}}}


def grounded_prompt(question: str, passages: list[tuple[str, str]]) -> str:
    """The augmented prompt: numbered passages, then the question, then the rules."""
    lines = ["Answer the question using only the passages below.",
             "Cite the passage number in square brackets after each fact.",
             "If the passages do not contain the answer, say that you do not know.", ""]
    for i, (source, text) in enumerate(passages, start=1):
        lines.append(f"[{i}] ({source}) {text}")
    lines += ["", f"Question: {question}"]
    return "\n".join(lines)
