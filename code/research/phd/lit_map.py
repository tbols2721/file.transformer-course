"""Build a topic and link map of the paper-explainer library, and check a reader's literature review.

PhD research 2 (tutorial/00_phd_research_2_the_craft_of_doctoral_research.md, §P2.2).

What it reads.  Every `paper/explainers/*.md` except the `_index_*.md` reading paths.  From each file:
the title (line 1), authors and year (line 2), the arXiv id, the library folder the PDF lives in
(the curated category), the chapters named on the "Read this when you reach" line, and every Markdown
link to another explainer (`foo_1234.5678.md`) or to another library PDF (`../0N_x/foo_1234.5678.pdf`).

What an edge means.  A -> B means "A's explainer links to B's explainer or PDF".  Explainers were written
for this tutorial, so an edge is a curated relatedness link, not a reference from the original paper's
bibliography.  Each edge is labelled by time: `backward` (B is older than A: citation-like), `forward`
(B is newer: a "what came after" link, which a real reference list cannot contain) or `same-year`.

Subcommands
  build       parse, cluster, and write lit_map.{json,md,dot,png} (default --out work/phd)
  experiment  how well do keyword clusters and link clusters recover the curated folders?  (seeds x ARI)
  check       the Part 2 done-when: your lit map, literature review and proposal exist and are filled in

  .venv/bin/python code/research/phd/lit_map.py build
  .venv/bin/python code/research/phd/lit_map.py experiment --seeds 10
  .venv/bin/python code/research/phd/lit_map.py check

build and experiment refuse to write under runs/ (author evidence); check only reads.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_EXPLAINERS = ROOT / "paper" / "explainers"
DEFAULT_OUT = ROOT / "work" / "phd"
REFERENCE = ROOT / "runs" / "research" / "reference"

# Sections that describe the tutorial rather than the paper's topic; excluded from keyword text only.
NON_TOPIC_SECTIONS = ("where it shows up in this tutorial", "check yourself", "how to read the paper")

STOPWORDS = set("""
a about above after again against all also although always among an and another any are aren around as at
be because been before being below between both but by can cannot could did do does doing done down during
each either else enough even every few first for from further had has have having he her here hers him his
how however i if in into is isn it its itself just last less like made make makes making many may me might
more most much must my never new no nor not now of off often on once one only onto or other others our out
over own per perhaps rather same second see seen several she should since so some still such than that the
their them then there these they this those though three through thus to too two under until up upon us use
used uses using very via was way we well were what when where whether which while who whom whose why will
with within without would yet you your
paper papers explainer explainers chapter chapters tutorial section sections table tables figure figures
appendix eq equation equations read reading reader check yourself answer answers question questions authors
author show shows showed shown result results report reports reported number numbers example examples
method methods idea ideas key step steps problem problems common misreading misreadings matter matters
why what came before after plain words arxiv et al pdf md www http https org com html abs
does doesn don isn aren wasn weren won t s e g i.e e.g.
""".split())

RELATIONS = ("mechanism", "baseline", "evaluation", "competing", "alternative-explanation", "background")
LOCATOR_RE = re.compile(r"(§\s*\d|\bsec(tion)?\.?\s*\d|\btable\s*\d|\bfig(ure)?\.?\s*\d|\beq(uation)?\.?\s*\(?\d|\balgorithm\s*\d|\bappendix\s*[a-z0-9])", re.I)
PLACEHOLDER_RE = re.compile(r"\{\{FILL[^}]*\}\}|_{4,}|\bTODO\b|\bTBD\b")


# --------------------------------------------------------------------------------------------- parse
def slug_of(name: str) -> str:
    """'hu_lora_2106.09685.md' -> 'hu_lora_2106.09685'; works for .pdf names and paths too."""
    return Path(name.split("#", 1)[0]).stem


def parse_explainer(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    title = lines[0].lstrip("# ").strip() if lines else path.stem
    byline = lines[1] if len(lines) > 1 else ""
    years = re.findall(r"\b(19[4-9]\d|20[0-3]\d)\b", byline)
    year = int(years[0]) if years else None
    authors = re.sub(r"\*\*", "", byline.split("·")[0]).strip()
    authors = re.sub(r",?\s*(19|20)\d\d\s*$", "", authors).strip()
    arxiv = re.search(r"arXiv\s+(\d{4}\.\d{4,5})", byline)
    pdf = re.search(r"`paper/([^`]+\.pdf)`", byline)
    category = "00_the_paper"
    if pdf and "/" in pdf.group(1):
        category = pdf.group(1).split("/", 1)[0]
    read_line = next((l for l in lines[:6] if "Read this when" in l), "")
    read_line = read_line.split("Difficulty")[0]
    chapters = sorted({int(c) for group in re.findall(r"Chapters?\s+([\d,\s and]+)", read_line)
                       for c in re.findall(r"\d{1,2}", group)})
    targets = []
    for target in re.findall(r"\]\(([^)\s]+)\)", text):
        if target.startswith("http") or "/tutorial/" in target:
            continue
        if target.split("#", 1)[0].endswith((".md", ".pdf")):
            targets.append(slug_of(target))
    # keyword text: drop non-topic sections, code fences, math, link targets
    kept, skip = [], False
    for line in lines[3:]:
        if line.startswith("## "):
            skip = any(s in line.lower() for s in NON_TOPIC_SECTIONS)
            continue
        if not skip:
            kept.append(line)
    body = "\n".join(kept)
    body = re.sub(r"```.*?```", " ", body, flags=re.S)
    body = re.sub(r"\\\[.*?\\\]|\$\$.*?\$\$|\\\(.*?\\\)|\$[^$\n]*\$", " ", body, flags=re.S)
    body = re.sub(r"\]\([^)]*\)", "]", body)
    minutes = re.search(r"\*\*Time:\*\*\s*~?\s*(\d+)\s*min", text)
    return {"slug": path.stem, "file": path.name, "words": len(text.split()),
            "stated_minutes": int(minutes.group(1)) if minutes else None, "title": title, "authors": authors, "year": year,
            "arxiv": arxiv.group(1) if arxiv else None, "category": category, "chapters": chapters,
            "targets": targets, "text": title + "\n" + body}


def load_library(explainers: Path) -> tuple[list[dict], str]:
    files = sorted(p for p in Path(explainers).glob("*.md") if not p.name.startswith("_"))
    if not files:
        raise SystemExit(f"no explainers found in {explainers}")
    digest = hashlib.sha256()
    for p in files:
        digest.update(p.name.encode())
        digest.update(p.read_bytes())
    return [parse_explainer(p) for p in files], digest.hexdigest()


def build_edges(nodes: list[dict]) -> list[dict]:
    index = {n["slug"]: n for n in nodes}
    edges, seen = [], set()
    for n in nodes:
        for t in n["targets"]:
            if t == n["slug"] or t not in index or (n["slug"], t) in seen:
                continue
            seen.add((n["slug"], t))
            ya, yb = n["year"], index[t]["year"]
            direction = ("unknown" if ya is None or yb is None else
                         "backward" if yb < ya else "forward" if yb > ya else "same-year")
            edges.append({"src": n["slug"], "dst": t, "direction": direction})
    return edges


# ------------------------------------------------------------------------------------ text features
def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z][a-z0-9\-]{2,}", text.lower())
    return [w.strip("-") for w in words if w.strip("-") not in STOPWORDS and not w[-1].isdigit()]


def tfidf(nodes: list[dict], min_df: int = 2, max_df_frac: float = 0.5):
    docs = [Counter(tokenize(n["text"])) for n in nodes]
    df = Counter(w for d in docs for w in d)
    vocab = sorted(w for w, c in df.items() if c >= min_df and c <= max_df_frac * len(docs))
    col = {w: i for i, w in enumerate(vocab)}
    X = np.zeros((len(docs), len(vocab)))
    for i, d in enumerate(docs):
        for w, c in d.items():
            if w in col:
                X[i, col[w]] = (1 + math.log(c)) * math.log((1 + len(docs)) / (1 + df[w]))
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    X = X / np.where(norms == 0, 1, norms)
    return X, vocab


def kmeans(X: np.ndarray, k: int, seed: int, iters: int = 100) -> np.ndarray:
    """Spherical k-means (cosine) with k-means++ seeding. Deterministic for a given seed."""
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    k = min(k, n)
    centers = [X[rng.integers(n)]]
    for _ in range(1, k):
        d = np.min([1 - X @ c for c in centers], axis=0).clip(min=0)
        p = d / d.sum() if d.sum() > 0 else np.full(n, 1 / n)
        centers.append(X[rng.choice(n, p=p)])
    C = np.array(centers)
    labels = np.full(n, -1)
    for _ in range(iters):
        new = np.argmax(X @ C.T, axis=1)
        if np.array_equal(new, labels):
            break
        labels = new
        for j in range(k):
            members = X[labels == j]
            if len(members):
                c = members.sum(axis=0)
                C[j] = c / (np.linalg.norm(c) or 1)
    return labels


def spectral_labels(nodes: list[dict], edges: list[dict], k: int, seed: int) -> np.ndarray:
    """Cluster the undirected link graph: normalized-Laplacian eigenvectors, then k-means."""
    idx = {n["slug"]: i for i, n in enumerate(nodes)}
    A = np.zeros((len(nodes), len(nodes)))
    for e in edges:
        a, b = idx[e["src"]], idx[e["dst"]]
        A[a, b] = A[b, a] = 1
    d = A.sum(axis=1)
    dinv = 1 / np.sqrt(np.where(d == 0, 1, d))
    L = np.eye(len(nodes)) - dinv[:, None] * A * dinv[None, :]
    _, vecs = np.linalg.eigh(L)
    U = vecs[:, :k]
    U = U / np.where(np.linalg.norm(U, axis=1, keepdims=True) == 0, 1, np.linalg.norm(U, axis=1, keepdims=True))
    return kmeans(U, k, seed)


def adjusted_rand_index(a, b) -> float:
    """Hubert-Arabie ARI: 1 = identical partitions, about 0 = chance agreement."""
    a, b = list(a), list(b)
    n = len(a)
    pairs = lambda x: x * (x - 1) / 2
    table = Counter(zip(a, b))
    sum_ij = sum(pairs(v) for v in table.values())
    sum_a = sum(pairs(v) for v in Counter(a).values())
    sum_b = sum(pairs(v) for v in Counter(b).values())
    expected = sum_a * sum_b / pairs(n)
    maximum = (sum_a + sum_b) / 2
    return 1.0 if maximum == expected else (sum_ij - expected) / (maximum - expected)


def purity(pred, truth) -> float:
    groups = defaultdict(list)
    for p, t in zip(pred, truth):
        groups[p].append(t)
    return sum(Counter(g).most_common(1)[0][1] for g in groups.values()) / len(pred)


# ---------------------------------------------------------------------------------------- the map
def build_map(explainers: Path, k: int = 8, seed: int = 0) -> dict:
    nodes, digest = load_library(explainers)
    edges = build_edges(nodes)
    X, vocab = tfidf(nodes)
    labels = kmeans(X, k, seed)
    indeg, outdeg = Counter(e["dst"] for e in edges), Counter(e["src"] for e in edges)
    clusters = []
    for j in sorted(set(labels.tolist())):
        members = [i for i in range(len(nodes)) if labels[i] == j]
        centroid = X[members].mean(axis=0)
        terms = [vocab[t] for t in np.argsort(-centroid)[:6]]
        cats = Counter(nodes[i]["category"] for i in members).most_common(1)[0]
        order = sorted(members, key=lambda i: (nodes[i]["year"] or 9999, -indeg[nodes[i]["slug"]]))
        clusters.append({"id": int(j), "terms": terms, "size": len(members),
                         "majority_category": cats[0], "majority_share": round(cats[1] / len(members), 3),
                         "reading_order": [nodes[i]["slug"] for i in order]})
    for i, n in enumerate(nodes):
        row = X[i]
        n["keywords"] = [vocab[t] for t in np.argsort(-row)[:5] if row[t] > 0]
        n["cluster"] = int(labels[i])
        n["in_degree"], n["out_degree"] = indeg[n["slug"]], outdeg[n["slug"]]
        del n["text"]
    directions = Counter(e["direction"] for e in edges)
    cat_of = {n["slug"]: n["category"] for n in nodes}
    cross = sum(cat_of[e["src"]] != cat_of[e["dst"]] for e in edges)
    stated = [n["stated_minutes"] for n in nodes if n["stated_minutes"] is not None]
    stats = {"explainers": len(nodes), "edges": len(edges), "vocabulary": len(vocab),
             "total_words": sum(n["words"] for n in nodes),
             "stated_reading_minutes": sum(stated),
             "edge_directions": dict(sorted(directions.items())),
             "cross_category_edges": cross,
             "orphans_in_degree_0": sum(1 for n in nodes if n["in_degree"] == 0),
             "isolated_no_links": sum(1 for n in nodes if n["in_degree"] == 0 and n["out_degree"] == 0),
             "ari_keywords_vs_folders": round(adjusted_rand_index(labels, [n["category"] for n in nodes]), 4),
             "purity_keywords_vs_folders": round(purity(labels, [n["category"] for n in nodes]), 4)}
    explainers = Path(explainers).resolve()
    shown = str(explainers.relative_to(ROOT)) if explainers.is_relative_to(ROOT) else explainers.name
    return {"explainers_dir": shown, "explainers_sha256": digest, "k": k, "seed": seed,
            "stats": stats, "clusters": clusters, "nodes": nodes, "edges": edges}


def render_markdown(m: dict) -> str:
    s, nodes = m["stats"], m["nodes"]
    by = {n["slug"]: n for n in nodes}
    out = ["# Literature map of the explainer library", "",
           f"Generated by `code/research/phd/lit_map.py build` (k={m['k']}, seed={m['seed']}). "
           f"Library hash `{m['explainers_sha256'][:16]}`. An edge A → B means A's explainer links to B; "
           "it is a curated relatedness link, not a bibliography entry. Each slug is the file "
           f"`{m['explainers_dir']}/<slug>.md`.", "",
           "## Summary", "", "| Quantity | Value |", "|---|---:|"]
    for key, val in s.items():
        if isinstance(val, dict):
            val = ", ".join(f"{k} {v}" for k, v in val.items())
        out.append(f"| {key} | {val} |")
    out += ["", "## Topic clusters (keyword k-means)", "",
            "| Cluster | Size | Top terms | Majority folder (share) | Read in this order (oldest first) |",
            "|---:|---:|---|---|---|"]
    for c in m["clusters"]:
        order = ", ".join(c["reading_order"][:8]) + (" …" if c["size"] > 8 else "")
        out.append(f"| {c['id']} | {c['size']} | {', '.join(c['terms'])} | "
                   f"{c['majority_category']} ({c['majority_share']:.2f}) | {order} |")
    hubs = sorted(nodes, key=lambda n: (-n["in_degree"], n["slug"]))[:10]
    out += ["", "## Hubs: most-linked explainers (in-degree)", "", "| Explainer | Year | In | Out | Folder |",
            "|---|---:|---:|---:|---|"]
    out += [f"| {n['slug']} | {n['year']} | {n['in_degree']} | {n['out_degree']} | {n['category']} |" for n in hubs]
    orphans = sorted((n for n in nodes if n["in_degree"] == 0), key=lambda n: n["slug"])
    out += ["", f"## Orphans: no other explainer links here ({len(orphans)})", "",
            ", ".join(n["slug"] for n in orphans) or "(none)"]
    cats = sorted({n["category"] for n in nodes})
    counts = Counter((by[e["src"]]["category"], by[e["dst"]]["category"]) for e in m["edges"])
    short = [c.split("_", 1)[-1][:10] for c in cats]
    out += ["", "## Links between library folders (row → column)", "",
            "| from \\ to | " + " | ".join(short) + " |", "|---|" + "---:|" * len(cats)]
    for c, sh in zip(cats, short):
        out.append(f"| {sh} | " + " | ".join(str(counts[(c, d)]) for d in cats) + " |")
    out += ["", "## Every explainer", "", "| Explainer | Year | Folder | Cluster | Keywords | Chapters |",
            "|---|---:|---|---:|---|---|"]
    for n in sorted(nodes, key=lambda n: (n["cluster"], n["year"] or 9999, n["slug"])):
        out.append(f"| `{n['slug']}` | {n['year']} | {n['category']} | "
                   f"{n['cluster']} | {', '.join(n['keywords'])} | {', '.join(map(str, n['chapters']))} |")
    return "\n".join(out) + "\n"


def render_dot(m: dict) -> str:
    lines = ["digraph lit_map {", '  graph [rankdir=LR, overlap=false, splines=true];',
             '  node [shape=box, style="rounded", fontsize=9];']
    for c in m["clusters"]:
        lines.append(f'  subgraph cluster_{c["id"]} {{ label="{c["id"]}: {", ".join(c["terms"][:3])}";')
        for slug in c["reading_order"]:
            lines.append(f'    "{slug}";')
        lines.append("  }")
    for e in m["edges"]:
        style = "solid" if e["direction"] == "backward" else "dashed"
        lines.append(f'  "{e["src"]}" -> "{e["dst"]}" [style={style}];')
    lines.append("}")
    return "\n".join(lines) + "\n"


def render_png(m: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nodes = sorted(m["nodes"], key=lambda n: (n["category"], n["year"] or 9999, n["slug"]))
    cats = sorted({n["category"] for n in nodes})
    palette = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948", "#52514e"]
    color = {c: palette[i % len(palette)] for i, c in enumerate(cats)}
    gap, total = 3, len(nodes) + 3 * len(cats)
    pos, k, sector = {}, 0, {}
    for c in cats:
        members = [n for n in nodes if n["category"] == c]
        start = k
        for n in members:
            a = 2 * math.pi * k / total
            pos[n["slug"]] = (math.cos(a), math.sin(a))
            k += 1
        sector[c] = 2 * math.pi * (start + (len(members) - 1) / 2) / total
        k += gap
    fig, ax = plt.subplots(figsize=(10, 10), dpi=120)
    fig.patch.set_facecolor("#fcfcfb")
    for e in m["edges"]:
        (x0, y0), (x1, y1) = pos[e["src"]], pos[e["dst"]]
        ax.plot([x0, x1], [y0, y1], color="#b8b7b0", lw=0.5, alpha=0.6, zorder=1)
    for n in nodes:
        x, y = pos[n["slug"]]
        ax.scatter([x], [y], s=12 + 9 * n["in_degree"], color=color[n["category"]],
                   edgecolor="#fcfcfb", linewidth=1.5, zorder=2)
    hubs = sorted(nodes, key=lambda n: -n["in_degree"])[:8]
    for n in hubs:
        x, y = pos[n["slug"]]
        ax.annotate(n["slug"].rsplit("_", 1)[0], (x, y), xytext=(x * 0.93, y * 0.93), fontsize=7,
                    color="#0b0b0b", ha="right" if x >= 0 else "left", va="center",
                    bbox=dict(boxstyle="round,pad=0.15", fc="#fcfcfb", ec="none", alpha=0.85))
    for c, a in sector.items():
        ax.text(1.28 * math.cos(a), 1.28 * math.sin(a), c.split("_", 1)[-1].replace("_", " "),
                fontsize=9, color="#0b0b0b", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.25", fc="#fcfcfb", ec=color[c], lw=1.5))
    s = m["stats"]
    ax.set_title(f"Explainer library: {s['explainers']} explainers, {s['edges']} links "
                 "(node size = incoming links; colour and sector = library folder)", fontsize=10, color="#0b0b0b")
    ax.set_xlim(-1.55, 1.55)
    ax.set_ylim(-1.45, 1.45)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


# ---------------------------------------------------------------------------------------- experiment
def experiment(explainers: Path, k: int, seeds: int, permutations: int) -> dict:
    nodes, digest = load_library(explainers)
    edges = build_edges(nodes)
    truth = [n["category"] for n in nodes]
    X, _ = tfidf(nodes)
    rows = []
    for seed in range(seeds):
        kw = kmeans(X, k, seed)
        ln = spectral_labels(nodes, edges, k, seed)
        rows.append({"seed": seed, "ari_keywords": adjusted_rand_index(kw, truth),
                     "ari_links": adjusted_rand_index(ln, truth),
                     "purity_keywords": purity(kw, truth), "purity_links": purity(ln, truth)})
    rng = np.random.default_rng(12345)
    base = kmeans(X, k, 0)
    null = sorted(adjusted_rand_index(rng.permutation(base), truth) for _ in range(permutations))

    def summary(key):
        v = np.array([r[key] for r in rows])
        return {"mean": round(float(v.mean()), 4), "sd": round(float(v.std(ddof=1)), 4) if len(v) > 1 else 0.0,
                "min": round(float(v.min()), 4), "max": round(float(v.max()), 4)}

    return {"explainers_sha256": digest, "k": k, "seeds": seeds, "n": len(nodes), "edges": len(edges),
            "rows": [{key: (round(val, 4) if isinstance(val, float) else val) for key, val in r.items()} for r in rows],
            "summary": {key: summary(key) for key in ("ari_keywords", "ari_links", "purity_keywords", "purity_links")},
            "null_ari_permutations": permutations,
            "null_ari_p95": round(float(np.quantile(null, 0.95)), 4),
            "null_ari_max": round(float(max(null)), 4)}


def render_experiment(r: dict) -> str:
    out = [f"Cluster-vs-folder agreement: n={r['n']} explainers, {r['edges']} links, k={r['k']}, seeds 0..{r['seeds']-1}",
           "", "seed  ari_keywords  ari_links  purity_keywords  purity_links"]
    for row in r["rows"]:
        out.append(f"{row['seed']:>4}  {row['ari_keywords']:>12.4f}  {row['ari_links']:>9.4f}  "
                   f"{row['purity_keywords']:>15.4f}  {row['purity_links']:>12.4f}")
    for key, s in r["summary"].items():
        out.append(f"{key:<16} mean {s['mean']:.4f}  sd {s['sd']:.4f}  range [{s['min']:.4f}, {s['max']:.4f}]")
    out.append(f"null ARI (label permutations, n={r['null_ari_permutations']}): "
               f"95th percentile {r['null_ari_p95']:.4f}, max {r['null_ari_max']:.4f}")
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------------------------- check
def _section(text: str, heading: str) -> str:
    m = re.search(rf"^##\s+{re.escape(heading)}[^\n]*\n(.*?)(?=^##\s|\Z)", text, flags=re.M | re.S | re.I)
    return m.group(1).strip() if m else ""


def _strip_comments(text: str) -> str:
    return re.sub(r"<!--.*?-->", "", text, flags=re.S)


PROPOSAL_SECTIONS = ("Research question", "Why it matters", "Closest prior work", "Hypotheses",
                     "Falsifiable predictions", "Design", "Risks", "Timeline", "Ethics and data", "Heilmeier")


def _show(path: Path) -> str:
    """Print paths relative to the working directory when possible (shorter, and no home directory)."""
    path = Path(path).resolve()
    return str(path.relative_to(Path.cwd())) if path.is_relative_to(Path.cwd()) else str(path)


def check(directory: Path, explainers: Path, min_rows: int = 12, min_clusters: int = 3) -> list[str]:
    """Return a list of failures; empty means the Part 2 artefact is complete. Checks form, not quality."""
    fails = []
    directory = Path(directory)
    map_path, review, proposal = directory / "lit_map.json", directory / "literature_review.md", directory / "research_proposal.md"
    m = None
    if not map_path.exists():
        fails.append(f"missing {_show(map_path)} (run: lit_map.py build)")
    else:
        m = json.loads(map_path.read_text())
        _, digest = load_library(explainers)
        if m.get("explainers_sha256") != digest:
            fails.append("lit_map.json was not built from this checkout's explainers (rebuild it)")
    if not review.exists():
        fails.append(f"missing {_show(review)} (copy code/research/phd/templates/literature_review.md)")
    else:
        text = _strip_comments(review.read_text())
        if PLACEHOLDER_RE.search(text):
            fails.append(f"literature_review.md still has a placeholder: {PLACEHOLDER_RE.search(text).group(0)!r}")
        q = _section(text, "Research question")
        if len(q.split()) < 8:
            fails.append("literature_review.md: '## Research question' needs one full sentence (>= 8 words)")
        table = [l for l in _section(text, "Papers").splitlines()
                 if l.startswith("|") and not re.match(r"^\|[\s:|-]*$", l)]
        rows = table[1:]  # first table line is the header
        slugs = {n["slug"]: n for n in (m["nodes"] if m else [])}
        good, clusters = 0, set()
        for line in rows:
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) < 6:
                fails.append(f"row has {len(cells)} cells, needs 6: {line[:60]}")
                continue
            slug, claim, locator, relation, depth, use = cells[:6]
            problems = []
            if m and slug.strip("`") not in slugs:
                problems.append(f"unknown explainer slug {slug!r}")
            if len(claim.split()) < 6:
                problems.append("claim shorter than 6 words")
            if not LOCATOR_RE.search(locator):
                problems.append(f"locator {locator!r} names no §/Table/Figure/Eq/Algorithm/Appendix")
            if relation.lower() not in RELATIONS:
                problems.append(f"relation {relation!r} not one of {', '.join(RELATIONS)}")
            if depth not in {"1", "2", "3"}:
                problems.append(f"depth {depth!r} must be pass 1, 2 or 3")
            if len(use.split()) < 4:
                problems.append("'use in my project' shorter than 4 words")
            if problems:
                fails.append(f"row {slug}: " + "; ".join(problems))
            else:
                good += 1
                if m:
                    clusters.add(slugs[slug.strip("`")]["cluster"])
        if good < min_rows:
            fails.append(f"literature_review.md: {good} complete paper rows, need >= {min_rows}")
        if m and len(clusters) < min_clusters:
            fails.append(f"literature_review.md: rows span {len(clusters)} map clusters, need >= {min_clusters}")
        gap = _section(text, "Gap")
        if len(gap.split()) < 25:
            fails.append("literature_review.md: '## Gap' needs a paragraph (>= 25 words)")
        if not _section(text, "Search log"):
            fails.append("literature_review.md: '## Search log' is empty (queries, dates, counts)")
    if not proposal.exists():
        fails.append(f"missing {_show(proposal)} (copy code/research/phd/templates/research_proposal.md)")
    else:
        text = _strip_comments(proposal.read_text())
        if PLACEHOLDER_RE.search(text):
            fails.append(f"research_proposal.md still has a placeholder: {PLACEHOLDER_RE.search(text).group(0)!r}")
        for heading in PROPOSAL_SECTIONS:
            body = _section(text, heading)
            if len(body.split()) < 10:
                fails.append(f"research_proposal.md: '## {heading}' is missing or under 10 words")
        if not re.search(r"\d", _section(text, "Falsifiable predictions")):
            fails.append("research_proposal.md: falsifiable predictions contain no number (threshold)")
    # your work, not the author's: a byte copy of the reference example does not count
    ref_dir = REFERENCE / "phd" / "part2"
    if directory.resolve() != ref_dir.resolve():
        for name in ("literature_review.md", "research_proposal.md"):
            mine, ref = directory / name, ref_dir / name
            if mine.exists() and ref.exists() and mine.read_bytes().strip() == ref.read_bytes().strip():
                fails.append(f"{name} is identical to the author's reference example "
                             f"({_show(ref)}); write your own")
    return fails


# ------------------------------------------------------------------------------------------------ CLI
def guard_out(parser, out: Path) -> Path:
    out = Path(out).resolve()
    if out.is_relative_to((ROOT / "runs").resolve()):
        parser.error("--out must not be under runs/ (author evidence); "
                     "your work goes to work/phd/")
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("build", "experiment", "check"):
        p = sub.add_parser(name)
        p.add_argument("--explainers", type=Path, default=DEFAULT_EXPLAINERS)
        p.add_argument("--out", type=Path, default=DEFAULT_OUT,
                       help="output directory (build/experiment; never under runs/) "
                            "or the directory to check (read-only)")
        if name in ("build", "experiment"):
            p.add_argument("--k", type=int, default=8)
        if name == "build":
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--no-png", action="store_true")
        if name == "experiment":
            p.add_argument("--seeds", type=int, default=10)
            p.add_argument("--permutations", type=int, default=200)
    args = parser.parse_args(argv)
    out = Path(args.out).resolve() if args.cmd == "check" else guard_out(parser, args.out)

    if args.cmd == "build":
        out.mkdir(parents=True, exist_ok=True)
        m = build_map(args.explainers, args.k, args.seed)
        (out / "lit_map.json").write_text(json.dumps(m, indent=1) + "\n")
        (out / "lit_map.md").write_text(render_markdown(m))
        (out / "lit_map.dot").write_text(render_dot(m))
        if not args.no_png:
            render_png(m, out / "lit_map.png")
        print(json.dumps(m["stats"], indent=1))
        hubs = sorted(m["nodes"], key=lambda n: (-n["in_degree"], n["slug"]))[:5]
        print("top in-degree:", ", ".join(f"{n['slug']}={n['in_degree']}" for n in hubs))
        for c in m["clusters"]:
            print(f"cluster {c['id']} (n={c['size']}, {c['majority_category']} {c['majority_share']:.2f}): "
                  + ", ".join(c["terms"]))
        print(f"wrote {_show(out)}/lit_map.{{json,md,dot{'' if args.no_png else ',png'}}}")
    elif args.cmd == "experiment":
        out.mkdir(parents=True, exist_ok=True)
        r = experiment(args.explainers, args.k, args.seeds, args.permutations)
        (out / "cluster_agreement.json").write_text(json.dumps(r, indent=1) + "\n")
        text = render_experiment(r)
        (out / "cluster_agreement.txt").write_text(text)
        print(text, end="")
        print(f"wrote {_show(out)}/cluster_agreement.{{json,txt}}")
    else:
        fails = check(out, args.explainers)
        if fails:
            print(f"NOT DONE: {len(fails)} problem(s) in {_show(out)}")
            for f in fails:
                print("  -", f)
            return 1
        print(f"DONE: {_show(out)} has a current lit map, a complete literature review and a complete proposal")
    return 0


if __name__ == "__main__":
    sys.exit(main())
