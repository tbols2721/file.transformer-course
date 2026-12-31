"""CPU checks for Chapter 38's tools: the Anki exporter, the diagnostic checker, the path audit
and the link integrity of the study guide, the hub and the diagnostic."""
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

from runs_artefacts import require_runs

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


anki = _load("anki_export_38", HERE / "anki_export.py")
diag = _load("diagnostic_check_38", HERE / "diagnostic_check.py")


# ----------------------------------------------------------------------------- Anki exporter
@pytest.mark.parametrize("item,q,a", [
    ("What is 2+2? *(4, by counting)*", "What is 2+2?", "4, by counting"),
    ("Why scale? *Variance grows with d_k.*", "Why scale?", "Variance grows with d_k."),
    ("**Does tmux survive?** No. *It does.*", "Does tmux survive?", "No. *It does.*"),
    ("**Why kill?** *Because.*", "Why kill?", "Because."),
    ("Does exec fork? **Answer:** no.", "Does exec fork?", "no."),
    ("Is it typed? **No. Only documented.**", "Is it typed?", "No. Only documented."),
    ("Derive the softmax Jacobian.", "Derive the softmax Jacobian.", ""),
])
def test_split_qa_formats(item, q, a):
    assert anki.split_qa(item) == (q, a)


def test_check_yourself_items_skip_code_and_stop_at_next():
    text = "\n".join([
        "## ✅ Check yourself", "", "1. First? *(one)*", "2. Second,", "   continued? *(two)*",
        "```python", "3. not an item", "```", "", "Next: [x](y.md)", "4. after next",
    ])
    items = anki.check_yourself_items(text)
    assert items == ["First? *(one)*", "Second, continued? *(two)*"]


def test_bold_numbered_items():
    text = "### ✅ Check yourself\n\n**1. Does tmux survive?** Yes, the server owns it.\n\n**2. Why?** *Because.*\n"
    items = anki.check_yourself_items(text)
    assert [anki.split_qa(i) for i in items] == [("Does tmux survive?", "Yes, the server owns it."),
                                                 ("Why?", "Because.")]


def test_whiteboard_tasks_trim_advice():
    line = ("**Whiteboard, from memory:** derive dQ from dS and show the scale. "
            "Repeat tomorrow and a week later; keep the prompt.")
    assert anki.whiteboard_tasks(line) == ["derive dQ from dS and show the scale."]
    assert anki.whiteboard_tasks("Add the whiteboard retry to your list.") == []


def test_chapter_keys_and_parts():
    assert anki.chapter_key("06_attention_intuition.md") == "ch06"
    assert anki.chapter_key("27b_networking_for_ml.md") == "ch27b"
    assert anki.chapter_key("28c_spark_command_patterns.md") == "ch28c"
    assert anki.chapter_key("00_primer_git.md") == "d0_primer_git"
    assert anki.chapter_key("00_foundations_ai_ml_deep_learning.md") == "ch00"
    assert anki.part_of("44_debugging_training_runs.md") == "V"


def test_mathjax_conversion():
    assert anki.to_mathjax("softmax of $[0, \\ln 3]$") == "softmax of \\([0, \\ln 3]\\)"
    assert anki.to_mathjax("$$a=b$$") == "\\[a=b\\]"


def test_real_deck_renders_valid_tsv():
    cards = anki.collect(sorted((ROOT / "tutorial").glob("*.md")))
    assert len(cards) >= 500
    out = anki.render(cards).splitlines()
    header = [ln for ln in out if ln.startswith("#")]
    rows = [ln for ln in out if not ln.startswith("#")]
    assert "#separator:tab" in header and "#guid column:1" in header and "#tags column:4" in header
    assert all(len(r.split("\t")) == 4 for r in rows)
    guids = [r.split("\t")[0] for r in rows]
    assert len(guids) == len(set(guids))
    assert sum(" whiteboard " in r.split("\t")[3] + " " for r in rows) >= 40


def _anki_fixture(tmp_path, text):
    path = tmp_path / "06_fixture.md"
    path.write_text(text, encoding="utf-8")
    return anki.cards_for_file(path)


def test_anki_attached_solution_keeps_all_content(tmp_path):
    body = r"""First compute $2+2$.

| input | output |
|---|---|
| 2 | 4 |

```text
1. This is output, not another question or answer.
```

> Keep this caveat.

$$
2+2=4
$$

The final paragraph explains why."""
    cards = _anki_fixture(tmp_path, "## ✅ Check yourself\n\n1. Compute it?\n\n"
                          "<details>\n<summary>Worked solution</summary>\n\n"
                          + body + "\n\n</details>\n\nNext: another lesson\n")
    assert len(cards) == 1
    assert cards[0].front == "Compute it?"
    assert cards[0].back == anki.clean(body)


def test_anki_multiple_attached_solutions_and_restarted_numbering(tmp_path):
    cards = _anki_fixture(tmp_path, """## ✅ Check yourself
1. First question?

<details><summary>Worked solution</summary>
First answer.
</details>

2. Second question?

<details><summary>Worked solution</summary>
Second answer.
</details>

## Another section
## ✅ Check yourself
1. First question?

<details><summary>Worked solution</summary>
A different answer in this section.
</details>
""")
    assert [c.back for c in cards] == ["First answer.", "Second answer.",
                                      "A different answer in this section."]


@pytest.mark.parametrize("summary", ["Answers", "Worked solutions", "Worked solutions: open after your attempts"])
def test_anki_matching_numbered_answers(tmp_path, summary):
    cards = _anki_fixture(tmp_path, f"""## ✅ Check yourself
1. First question?
2. Second question?

<details><summary>{summary}</summary>

1. First answer.

   Keep the second paragraph.

   ```text
2. A code line is not an answer marker.
   ```
2. Second answer.
   Keep the continuation too.

</details>
""")
    assert cards[0].back == ("First answer. Keep the second paragraph. ```text "
                              "2. A code line is not an answer marker. ```")
    assert cards[1].back == "Second answer. Keep the continuation too."
    # Preserve the legacy answer rows too, rather than silently deleting GUIDs.
    assert len(cards) == 4
    assert all(c.back.startswith("Answer in ") for c in cards[2:])


def test_anki_explicit_check_answers_can_cover_a_subset(tmp_path):
    cards = _anki_fixture(tmp_path, """## ✅ Check yourself
1. First question?
2. Second question?
3. Existing answer? *(Keep exactly.)*

<details><summary>Explained answers to checks 1 and 2</summary>

**Check 1.** First answer.

Keep this explanation too.

**Check 2.** Second answer.

</details>
""")
    assert [c.back for c in cards] == ["First answer. Keep this explanation too.",
                                      "Second answer.", "Keep exactly."]


def test_anki_inline_answer_followed_by_explanation_preserves_front(tmp_path):
    item = "Which units switch off? *(Units 3 and 5 (negative inputs).)* Full explanation follows."
    cards = _anki_fixture(tmp_path, "## ✅ Check yourself\n1. " + item + "\n")
    assert cards[0].back == "Units 3 and 5 (negative inputs). Full explanation follows."
    assert cards[0].front == item  # Existing GUID hashed this entire front.
    old = anki.Card("06_fixture.md", "check", item, "Answer in the lesson.")
    assert cards[0].guid == old.guid


def test_anki_no_answer_anywhere_keeps_fallback(tmp_path):
    cards = _anki_fixture(tmp_path, "## ✅ Check yourself\n1. Explain this yourself.\n")
    assert cards[0].back == "Answer in 06_fixture.md, '✅ Check yourself' (and the section it points to)."


def test_anki_guids_do_not_depend_on_answers(tmp_path):
    text = "## ✅ Check yourself\n1. What changes?\n\n"
    before = _anki_fixture(tmp_path, text)[0]
    after = _anki_fixture(tmp_path, text + "<details><summary>Worked solution</summary>\n"
                          "Only the answer.\n</details>\n")[0]
    revised = _anki_fixture(tmp_path, text + "<details><summary>Worked solution</summary>\n"
                            "A revised answer.\n</details>\n")[0]
    assert before.guid == after.guid == revised.guid
    assert len({before.back, after.back, revised.back}) == 3


@pytest.mark.parametrize("body", [
    "1. Only one answer.",
    "1. One.\n2. Two.\n3. Extra.",
    "2. Out of order.\n1. Out of order.",
    "1. Duplicated.\n1. Duplicated.",
    "3. Wrong number.\n4. Wrong number.",
    "Answers with an unassigned preamble.\n1. One.\n2. Two.",
    "**Check 1.** One.\n**Check 1.** Duplicate.",
    "**Check 3.** No such question.",
    "One unnumbered answer for two questions.",
])
def test_anki_ambiguous_lists_remain_unanswered(tmp_path, body):
    cards = _anki_fixture(tmp_path, "## ✅ Check yourself\n1. First?\n2. Second?\n\n"
                          "<details><summary>Answers</summary>\n\n" + body + "\n</details>\n")
    assert all(c.back.startswith("Answer in ") for c in cards[:2])


@pytest.mark.parametrize("separator", ["## Another section\n", "Next: elsewhere\n",
                                       "Unrelated exercise.\n\n", "**Sources.**\n\n"])
def test_anki_does_not_pair_across_boundaries(tmp_path, separator):
    cards = _anki_fixture(tmp_path, "## ✅ Check yourself\n1. First?\n\n" + separator
                          + "<details><summary>Worked solution</summary>\nWrong answer.\n</details>\n")
    assert cards[0].back.startswith("Answer in ")


def test_anki_unclosed_solution_does_not_absorb_next_check(tmp_path):
    cards = _anki_fixture(tmp_path, """## ✅ Check yourself
1. First?

<details><summary>Worked solution</summary>
Unclosed and unusable.

## ✅ Check yourself
1. Second?

<details><summary>Worked solution</summary>
Second answer.
</details>
""")
    assert cards[0].back.startswith("Answer in ")
    assert cards[1].back == "Second answer."


@pytest.mark.parametrize("solution", [
    "<details><summary>Hint</summary>Try multiplying.</details>",
    "<details><summary>Worked solution</summary>\n\n</details>",
    "<details><summary>Worked solution</summary>\n"
    "<details><summary>Another solution</summary>Ambiguous nesting.</details>\n</details>",
])
def test_anki_non_answers_and_nested_details_are_not_guessed(tmp_path, solution):
    cards = _anki_fixture(tmp_path, "## ✅ Check yourself\n1. First?\n\n" + solution + "\n")
    assert cards[0].back.startswith("Answer in ")


def test_anki_existing_answer_and_whiteboard_bytes_are_preserved(tmp_path):
    text = """## ✅ Check yourself
1. First? *(Original answer.)*

<details><summary>Worked solution</summary>
A different expanded answer.
</details>

### 🗣 Speak
Whiteboard task: derive the gradient and explain each term.
"""
    cards = _anki_fixture(tmp_path, text)
    expected = [
        anki.Card("06_fixture.md", "check", "First?", "Original answer."),
        anki.Card("06_fixture.md", "whiteboard", "Whiteboard: derive the gradient and explain each term.",
                  "Do it from memory on paper, timed. Then open 06_fixture.md (🗣 Speak block) "
                  "and score yourself with rubric B of code/research/rubrics.md."),
    ]
    assert anki.render(cards).encode() == anki.render(expected).encode()


# ----------------------------------------------------------------------------- diagnostic checker
def test_diagnostic_reference_solutions_pass():
    r = subprocess.run([sys.executable, str(HERE / "diagnostic_check.py"), "--self-test"],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "score 10/10" in r.stdout


def test_diagnostic_rejects_wrong_code_and_keeps_files(tmp_path):
    assert diag.main(["--init", str(tmp_path)]) == 0
    (tmp_path / "c02_softmax.py").write_text(
        "import numpy as np\ndef softmax(x):\n    e = np.exp(x)\n    return e / e.sum(-1, keepdims=True)\n")
    (tmp_path / "c04_attention.py").write_text(
        "import numpy as np\ndef attention(Q, K, V, mask=None):\n"
        "    s = Q @ np.swapaxes(K, -1, -2) / np.sqrt(Q.shape[-1])\n"
        "    w = np.exp(s - s.max(-1, keepdims=True)); w /= w.sum(-1, keepdims=True)\n"
        "    return w @ V, w\n")  # ignores the mask
    (tmp_path / "c03_causal_mask.py").write_text(
        "import numpy as np\ndef causal_mask(T):\n    return np.tril(np.ones((T, T), dtype=bool))\n")
    (tmp_path / "c09_numerical_grad.py").write_text("while True:\n    pass\n")
    res = {r["id"]: r for r in diag.check_dir(tmp_path, timeout=5)}
    assert res["c02"]["status"] == "FAIL"           # overflow at 1000 -> nan
    assert res["c04"]["status"] == "FAIL"           # mask ignored
    assert res["c03"]["status"] == "PASS"
    assert res["c01"]["status"] == "TODO"           # untouched stub
    assert res["c09"]["status"] == "ERROR" and "timeout" in res["c09"]["detail"]
    before = (tmp_path / "c03_causal_mask.py").read_text()
    diag.main(["--init", str(tmp_path)])            # never overwrites
    assert (tmp_path / "c03_causal_mask.py").read_text() == before


# ----------------------------------------------------------------------------- path audit and links
def test_prerequisite_parser_and_guide_paths():
    require_runs("runs/38")
    audit = _load("path_audit_38", ROOT / "runs" / "38" / "path_audit.py")
    p = audit.parse_prereqs
    assert p("> **Level:** 301–401. Assumes Chapters 8 (parameter counts, complexity, $6ND$), "
             "10 (training loop) and 19 (the lab GPT).") == {"8", "10", "19"}
    assert p("> **Level:** 401. Assumes Chapters 17–19, 22.11 and 36.") == {"17", "18", "19", "22", "36"}
    assert "27b" in p("> **Level:** 301. Assumes Chapters 2 and Part III.")
    assert p("> **Level:** 101. Assumes Chapter 4; keep Chapters 27 and 27b open.") == {"4"}
    graph = audit.prereq_graph()
    assert graph["28"] >= {"4", "22"}
    audit.ALL_KEYS.update(audit.key_of(f.name) for f in (ROOT / "tutorial").glob("*.md"))
    guide = (ROOT / "tutorial" / "38_study_guide.md").read_text()
    results = audit.audit(guide, graph, audit.hours_table(guide))
    assert len(results) == 6
    assert all(r["bad"] == [] for r in results), [(r["title"], r["bad"]) for r in results]


def test_links_in_hub_diagnostic_and_guide_resolve():
    require_runs("runs/38")
    r = subprocess.run([sys.executable, str(ROOT / "runs" / "38" / "check_links.py"),
                        "tutorial/00_START_HERE.md", "tutorial/00b_diagnostic.md", "tutorial/38_study_guide.md",
                        "code/research/skills_matrix.md"], cwd=ROOT, capture_output=True, text=True, timeout=60)
    broken = [line for line in r.stdout.splitlines() if line.startswith("BROKEN ")]
    # courses/ is tracked, but a partial copy of the tree (the Spark mirror) leaves it out.
    # Links into it cannot resolve there; every other broken link still fails.
    shelf = [] if (ROOT / "courses").is_dir() else [b for b in broken if " missing file ../courses/" in b]
    other = [b for b in broken if b not in shelf]
    assert not other and (r.returncode == 0 or shelf), r.stdout
    if shelf:
        pytest.skip(f"{len(shelf)} links into courses/ not checked: this copy has no courses/ directory "
                    "(every other link resolved); restore the tracked shelf from a clone with "
                    "`git archive HEAD courses | tar -x -C <copy>`")


def test_hub_links_every_tutorial_file():
    hub = (ROOT / "tutorial" / "00_START_HERE.md").read_text()
    missing = [f.name for f in (ROOT / "tutorial").glob("*.md")
               if f.name != "00_START_HERE.md" and f"]({f.name}" not in hub]
    assert missing == []
