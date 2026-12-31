"""PhD research 2: lit_map.py on a small fixture library (CPU, no network, about a second).

  OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/research/phd/test_phd_2.py -q -p no:cacheprovider
"""
import importlib.util
import json
import shutil
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
spec = importlib.util.spec_from_file_location("lit_map", HERE / "lit_map.py")
lm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lm)

BODY = {
    "attn": "attention query key value softmax heads attention scores alignment decoder",
    "opt": "optimizer gradient momentum learning rate warmup schedule gradient decay",
}

FIXTURE = [
    # slug, year, folder, topic, links (targets as written in Markdown)
    ("alpha_attn_1409.0001", 2014, "01_foundations", "attn", ["beta_attn_1706.0002.md"]),
    ("beta_attn_1706.0002", 2017, "01_foundations", "attn",
     ["alpha_attn_1409.0001.md", "gamma_attn_1906.0003.md", "beta_attn_1706.0002.md", "https://x.org/a.md"]),
    ("gamma_attn_1906.0003", 2019, "02_architecture", "attn", ["../01_foundations/alpha_attn_1409.0001.pdf"]),
    ("delta_opt_1412.0004", 2014, "03_optim", "opt", ["epsilon_opt_1711.0005.md#section"]),
    ("epsilon_opt_1711.0005", 2017, "03_optim", "opt",
     ["delta_opt_1412.0004.md", "missing_paper_2001.0000.md", "../../tutorial/18_optimization_deep_dive.md"]),
    ("zeta_opt_2001.0006", 2020, "03_optim", "opt", ["delta_opt_1412.0004.md", "delta_opt_1412.0004.md"]),
]


def write_library(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for slug, year, folder, topic, links in FIXTURE:
        arxiv = slug.rsplit("_", 1)[1]
        link_text = " ".join(f"[see]({t})" for t in links)
        (directory / f"{slug}.md").write_text(
            f"# {slug.split('_')[0].title()} paper\n"
            f"**Ann Author and Bo Writer, {year}** · arXiv {arxiv} · `paper/{folder}/{slug}.pdf`\n"
            f"**Read this when you reach:** Chapter 0{len(links)} (topic); Chapter 18 (more) · **Difficulty:** 3/5\n\n"
            f"## The problem (what was broken before)\n\n{BODY[topic]} {BODY[topic]} {slug.split('_')[0]}\n\n"
            f"## Why it matters and what came after\n\n{link_text}\n\n"
            f"## Where it shows up in this tutorial\n\ntutorialonlyword chapter\n")
    (directory / "_index_01.md").write_text("# index, must be skipped\n")
    return directory


@pytest.fixture()
def library(tmp_path):
    return write_library(tmp_path / "explainers")


def test_parse_header_and_links(library):
    n = lm.parse_explainer(library / "beta_attn_1706.0002.md")
    assert (n["year"], n["arxiv"], n["category"]) == (2017, "1706.0002", "01_foundations")
    assert n["chapters"] == [4, 18]
    assert n["authors"] == "Ann Author and Bo Writer"
    # http links skipped; self link kept here but dropped when edges are built
    assert n["targets"] == ["alpha_attn_1409.0001", "gamma_attn_1906.0003", "beta_attn_1706.0002"]
    assert "tutorialonlyword" not in n["text"]  # the tutorial section is not topic text
    g = lm.parse_explainer(library / "gamma_attn_1906.0003.md")
    assert g["targets"] == ["alpha_attn_1409.0001"]  # a library PDF link resolves to its explainer


def test_index_files_skipped_and_hash_changes(library):
    nodes, digest = lm.load_library(library)
    assert len(nodes) == len(FIXTURE)
    (library / "zeta_opt_2001.0006.md").write_text((library / "zeta_opt_2001.0006.md").read_text() + "x")
    assert lm.load_library(library)[1] != digest


def test_edges_dedupe_direction_and_unknown_targets(library):
    nodes, _ = lm.load_library(library)
    edges = lm.build_edges(nodes)
    pairs = {(e["src"], e["dst"]): e["direction"] for e in edges}
    assert len(edges) == len(pairs) == 7  # self link, unknown target, tutorial link and duplicate removed
    assert pairs[("alpha_attn_1409.0001", "beta_attn_1706.0002")] == "forward"
    assert pairs[("beta_attn_1706.0002", "alpha_attn_1409.0001")] == "backward"
    assert pairs[("zeta_opt_2001.0006", "delta_opt_1412.0004")] == "backward"
    assert not any("missing_paper" in d for _, d in pairs)


def test_adjusted_rand_index_known_values():
    assert lm.adjusted_rand_index([0, 0, 1, 1], ["a", "a", "b", "b"]) == pytest.approx(1.0)
    assert lm.adjusted_rand_index([1, 1, 0, 0], [0, 0, 1, 1]) == pytest.approx(1.0)
    # every pair split differently: sum_ij = 0, expected = 2*2/6, max = 2 -> (0 - 2/3)/(2 - 2/3) = -0.5
    assert lm.adjusted_rand_index([0, 0, 1, 1], [0, 1, 0, 1]) == pytest.approx(-0.5)
    assert lm.purity([0, 0, 1, 1], ["a", "a", "a", "b"]) == pytest.approx(0.75)


def test_kmeans_deterministic_and_separates_topics(library):
    nodes, _ = lm.load_library(library)
    X, vocab = lm.tfidf(nodes)  # min_df=2 drops the per-paper names; topic words survive
    a, b = lm.kmeans(X, 2, seed=3), lm.kmeans(X, 2, seed=3)
    assert (a == b).all()
    topic_of = {slug: t for slug, _, _, t, _ in FIXTURE}
    topics = [topic_of[n["slug"]] for n in nodes]  # load_library sorts by file name
    assert lm.adjusted_rand_index(a, topics) == pytest.approx(1.0)


def test_build_map_outputs(library, tmp_path):
    out = tmp_path / "out"
    assert lm.main(["build", "--explainers", str(library), "--out", str(out), "--k", "2"]) == 0
    m = json.loads((out / "lit_map.json").read_text())
    assert m["stats"]["explainers"] == 6 and m["stats"]["edges"] == 7
    assert m["stats"]["orphans_in_degree_0"] == 1  # only zeta_opt receives no links
    assert m["stats"]["edge_directions"] == {"backward": 4, "forward": 3}
    md = (out / "lit_map.md").read_text()
    assert "## Hubs" in md and "zeta_opt_2001.0006" in md
    dot = (out / "lit_map.dot").read_text()
    assert dot.startswith("digraph") and dot.count("->") == 7
    assert (out / "lit_map.png").stat().st_size > 10_000


def test_experiment_runs_on_fixture(library, tmp_path):
    r = lm.experiment(library, k=2, seeds=3, permutations=20)
    assert len(r["rows"]) == 3 and set(r["summary"]) >= {"ari_keywords", "ari_links"}
    assert -1.0 <= r["null_ari_p95"] <= 1.0


@pytest.mark.parametrize("cmd", ["build", "experiment"])
def test_refuses_reference_output(cmd, library):
    with pytest.raises(SystemExit) as err:
        lm.main([cmd, "--explainers", str(library), "--out", str(ROOT / "runs/research/reference/phd/part2/x")])
    assert err.value.code == 2


def _filled_review(slugs):
    rows = "\n".join(f"| {s} | this paper claims something specific about its topic | Table 2 | mechanism | 2 | "
                     f"use it as the reference mechanism |" for s in slugs)
    return ("# Living literature review: fixture\n\n## Research question\n\n"
            "Does the fixture question have enough words to count as a sentence here?\n\n"
            "## Search log\n\n| Date | Tool | Query | Screened | Kept |\n|---|---|---|---:|---:|\n"
            "| 2026-10-06 | lit_map | attention | 6 | 3 |\n\n"
            "## Papers\n\n| slug | claim | locator | relation | depth | use in my project |\n|---|---|---|---|---|---|\n"
            f"{rows}\n\n## Gap\n\n" + " ".join(["gap"] * 30) + "\n")


def _filled_proposal():
    text = "# Research proposal: fixture\n\n"
    for h in lm.PROPOSAL_SECTIONS:
        text += f"## {h}\n\n" + " ".join(["word"] * 12) + (" threshold 0.05" if h.startswith("Falsifiable") else "") + "\n\n"
    return text


def test_check_fails_on_fresh_directory_and_raw_templates(library, tmp_path):
    work = tmp_path / "phd"
    work.mkdir()
    fails = lm.check(work, library)
    assert len(fails) == 3 and all(f.startswith("missing") for f in fails)
    lm.main(["build", "--explainers", str(library), "--out", str(work), "--k", "2", "--no-png"])
    for name in ("literature_review.md", "research_proposal.md"):
        shutil.copy(HERE / "templates" / name, work / name)
    fails = lm.check(work, library, min_rows=3, min_clusters=1)
    assert any("placeholder" in f for f in fails)
    assert not any(f.startswith("missing") for f in fails)


def test_check_passes_after_filling_and_catches_bad_rows(library, tmp_path):
    work = tmp_path / "phd"
    lm.main(["build", "--explainers", str(library), "--out", str(work), "--k", "2", "--no-png"])
    (work / "research_proposal.md").write_text(_filled_proposal())
    (work / "literature_review.md").write_text(_filled_review(
        ["alpha_attn_1409.0001", "beta_attn_1706.0002", "delta_opt_1412.0004"]))
    assert lm.check(work, library, min_rows=3, min_clusters=2) == []
    bad = _filled_review(["alpha_attn_1409.0001", "beta_attn_1706.0002", "nope_0000.0000"])
    (work / "literature_review.md").write_text(bad.replace("Table 2", "somewhere", 1))
    fails = lm.check(work, library, min_rows=3, min_clusters=1)
    assert any("unknown explainer slug" in f for f in fails)
    assert any("names no §/Table" in f for f in fails)
    # a map built from a different library is rejected
    (library / "alpha_attn_1409.0001.md").write_text("# changed\n")
    assert any("not built from this checkout" in f for f in lm.check(work, library, min_rows=1, min_clusters=1))


def test_byte_copy_of_reference_example_is_refused(tmp_path):
    work = tmp_path / "phd"
    work.mkdir()
    ref = ROOT / "runs/research/reference/phd/part2"
    for name in ("literature_review.md", "research_proposal.md"):
        shutil.copy(ref / name, work / name)
    fails = lm.check(work, lm.DEFAULT_EXPLAINERS)
    assert sum("identical to the author's reference" in f for f in fails) == 2


def test_author_reference_example_is_complete_apart_from_hash():
    ref = ROOT / "runs/research/reference/phd/part2"
    fails = lm.check(ref, lm.DEFAULT_EXPLAINERS)
    assert [f for f in fails if "not built from this checkout" not in f] == []


# ------------------------------------------------------------------ §P2.2 graph primer (six-paper toy)
TOY_A = [[0, 1, 1, 0, 0, 0], [1, 0, 1, 0, 0, 0], [1, 1, 0, 1, 0, 0],
         [0, 0, 1, 0, 1, 1], [0, 0, 0, 1, 0, 1], [0, 0, 0, 1, 1, 0]]
PRIMER_DIR = ROOT / "runs/research/reference/phd/part2/graph_primer"
CHAPTER = ROOT / "tutorial/00_phd_research_2_the_craft_of_doctoral_research.md"


def test_graph_primer_laplacian_facts_and_fiedler_split():
    import numpy as np
    A = np.array(TOY_A, dtype=float)
    d = A.sum(axis=1)
    L = np.diag(d) - A
    assert np.allclose(L @ np.ones(6), 0)  # rows of D - A sum to zero
    Lsym = np.eye(6) - A / np.sqrt(np.outer(d, d))
    vals, vecs = np.linalg.eigh(Lsym)
    assert vals[0] == pytest.approx(0, abs=1e-12) and vals[1] > 1e-6  # one component, one zero
    u1 = vecs[:, 0]
    assert np.allclose(u1 / np.sqrt(d), (u1 / np.sqrt(d))[0])  # zero eigenvector is proportional to sqrt(d)
    u2 = vecs[:, 1]
    assert (np.sign(u2[:3]) == np.sign(u2[0])).all() and (np.sign(u2[3:]) == -np.sign(u2[0])).all()
    # Rayleigh quotient: sum over edges of (x_i/sqrt d_i - x_j/sqrt d_j)^2 equals the eigenvalue
    q = sum((u2[i] / np.sqrt(d[i]) - u2[j] / np.sqrt(d[j])) ** 2 for i, j in zip(*np.triu(A).nonzero()))
    assert q == pytest.approx(vals[1])
    # lit_map's own spectral clustering recovers the two triangles at every seed
    nodes = [{"slug": f"p{i}"} for i in range(6)]
    edges = [{"src": f"p{i}", "dst": f"p{j}"} for i, j in zip(*np.triu(A).nonzero())]
    for seed in range(5):
        assert lm.adjusted_rand_index(lm.spectral_labels(nodes, edges, 2, seed), [0, 0, 0, 1, 1, 1]) == 1.0


# Two things in the primer's printed output are the eigensolver's free choice, so they differ between
# LAPACK builds (x86 laptop vs the aarch64 Spark) without either being wrong:
#   1. the sign of an eigenvalue that is zero to rounding (about 1e-16), printed "-0.000" or "0.000";
#   2. the basis eigh returns for the three-fold zero eigenvalue of the real map (three components).
#      k-means on those rows is the same up to rounding, and rounding can move a boundary paper, so the
#      two real-map lines that run lit_map.spectral_labels are compared by format and tolerance.
SOLVER_DEPENDENT = ("lit_map.spectral_labels(k=8), seeds 0-2, ARI vs folders:",
                    "seeds 0-9 where the 39-explainer component's clusters hold nothing else:")


def _canon(line: str) -> str:
    """Drop the sign of a printed zero and collapse runs of spaces (the sign changes the column padding)."""
    import re
    line = re.sub(r"-(0\.0*)(?![0-9])", r"\1", line)
    return re.sub(r"\s+", " ", line.replace("[ ", "[")).strip()


def _primer_lines_match(live: str, recorded: str) -> list[str]:
    """Lines where a live run disagrees with the record, ignoring the eigensolver's free choices."""
    import re
    a, b = live.splitlines(), recorded.splitlines()
    if len(a) != len(b):
        return [f"line count {len(a)} != {len(b)}"]
    bad = []
    for x, y in zip(a, b):
        key = next((k for k in SOLVER_DEPENDENT if y.startswith(k)), None)
        if key is None:
            if _canon(x) != _canon(y):
                bad.append(x)
        elif not x.startswith(key):
            bad.append(x)
        elif "ARI" in key:
            got = [float(v) for v in re.findall(r"\d\.\d+", x.split(":", 1)[1])]
            # the record's ten-seed link range is [0.4150, 0.7401]; a different k-means start stays inside it
            if len(got) != 3 or not all(0.36 <= v <= 0.80 for v in got):
                bad.append(x)
        else:
            got = re.fullmatch(r"(\d+)/10", x.split(":", 1)[1].strip())
            if not got or int(got.group(1)) < 7:
                bad.append(x)
    return bad


def test_primer_comparison_ignores_solver_choices_but_catches_real_changes():
    rec = (PRIMER_DIR / "graph_primer.txt").read_text()
    assert _primer_lines_match(rec, rec) == []
    # the sign of a rounded zero is not a difference
    flipped = rec.replace("[-0.000  0.205", "[ 0.000  0.205").replace("[-0.000  0.000  0.000", "[ 0.000 -0.000  0.000")
    assert flipped != rec and _primer_lines_match(flipped, rec) == []
    # a boundary paper moving in k-means is not a difference; a collapse of the clustering is
    assert _primer_lines_match(rec.replace("0.4458, 0.5697]", "0.4458, 0.5728]"), rec) == []
    assert _primer_lines_match(rec.replace("0.4458, 0.5697]", "0.4458, 0.0100]"), rec) != []
    assert _primer_lines_match(rec.replace("nothing else: 9/10", "nothing else: 2/10"), rec) != []
    # any other number or sign still has to match exactly
    assert _primer_lines_match(rec.replace("u2 (Fiedler): [ 0.445", "u2 (Fiedler): [-0.445"), rec) != []
    assert _primer_lines_match(rec.replace("340 undirected edges", "341 undirected edges"), rec) != []
    assert _primer_lines_match(rec + "extra\n", rec) != []


def test_graph_primer_outputs_reproduce_and_match_chapter():
    import re
    import subprocess
    import sys
    recorded = (PRIMER_DIR / "graph_primer.txt").read_text()
    out = subprocess.run([sys.executable, str(PRIMER_DIR / "graph_primer.py"), "--real"],
                         capture_output=True, text=True, check=True).stdout
    assert _primer_lines_match(out, recorded) == []
    recorded_snip = (PRIMER_DIR / "snippet.txt").read_text()
    snip = subprocess.run([sys.executable, str(PRIMER_DIR / "snippet.py")],
                          capture_output=True, text=True, check=True).stdout
    assert _primer_lines_match(snip, recorded_snip) == []
    text = CHAPTER.read_text()
    primer = text.split("### A graph primer: from links to groups", 1)[1].split("### 🔬 Do", 1)[0]
    blocks = re.findall(r"^```text\n(.*?)^```", primer, flags=re.M | re.S)
    pasted = [l for b in blocks for l in b.splitlines() if l.strip() and l.strip() != "..."]
    assert len(pasted) >= 35  # every pasted output line in the primer
    # the chapter pastes the record, so it must match the recorded files character for character
    printed = set(recorded.splitlines()) | set(recorded_snip.splitlines())
    assert [l for l in pasted if l not in printed] == []
    assert "figures/phd/part2_graph_primer.png" in primer and (ROOT / "tutorial/figures/phd/part2_graph_primer.png").is_file()
