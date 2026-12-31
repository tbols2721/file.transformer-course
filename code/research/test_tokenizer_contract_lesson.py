"""Navigation and executed-example checks for the separately catalogued supplement."""
import ast
import importlib.util
from pathlib import Path
import re
import subprocess
import sys
import types

ROOT = Path(__file__).resolve().parents[2]
EXPECTED_CH14_HEADINGS = ['# Chapter 14: Tokenization from scratch', '### 🧠 Think: the question behind this chapter', '## 14.1 Why tokenization matters', '## 14.2 The BPE training algorithm, step by step', "### Reproducing Chapter 5's toy with our code", '### Training on the paper text', '## 14.3 Implementation walk-through: `BPETokenizer`', '### Constants and the pre-tokenizer', '### The two primitive operations', '### Training', '### Encoding', '### Decoding', '## 14.4 Encoding at inference: merges in learned order', '### Worked example: "lowest" with the toy tokenizer', '### Worked example: words with unseen parts', '### The same thing on the paper-trained tokenizer', '## 14.5 Byte-level BPE (GPT-2 and after)', '## 14.6 WordPiece and Unigram (SentencePiece)', '### WordPiece (BERT)', '### Unigram (SentencePiece)', '## 14.7 Tokenization pitfalls that affect models', '## 14.8 How the vocabulary connects to the model', '### 🔬 Do: an experiment, end to end', '### 🛠 Build: the artefact', '### 🗣 Speak: explain it out loud', "### 📓 Act: the researcher's log", '## ✅ Check yourself']


def test_chapter14_heading_indices_remain_established():
    text = (ROOT / "tutorial/14_tokenization_from_scratch.md").read_text()
    assert re.findall(r"^#{1,6} .+$", text, re.M) == EXPECTED_CH14_HEADINGS
    section = text.split("## 14.3 ", 1)[1].split("## 14.4 ", 1)[0]
    assert "](00_primer_tokenizer_text_contract.md)" in section


def test_supplement_has_its_own_terminal_catalogue_entry():
    spec = importlib.util.spec_from_file_location("contract_lesson", ROOT / "code/research/lesson.py")
    lesson = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lesson)
    catalogue = lesson.catalogue(ROOT)
    assert catalogue["ch14"].name == "14_tokenization_from_scratch.md"
    assert catalogue["day0/primer_tokenizer_text_contract"].name == "00_primer_tokenizer_text_contract.md"
    sections = lesson.split_sections(catalogue["day0/primer_tokenizer_text_contract"].read_text())
    assert any("T.2" in section.title for section in sections)
    assert lesson.work_path(ROOT, "day0/primer_tokenizer_text_contract") == ROOT / "work/day0/primer_tokenizer_text_contract"


def test_supplement_examples_and_explained_solutions_execute():
    process = subprocess.run([sys.executable, str(ROOT / "code/tokenizer_text_contract.py")],
                             capture_output=True, text=True, timeout=30)
    assert process.returncode == 0, process.stdout + process.stderr
    expected = (ROOT / "runs/bpe_identity_fix/supplement_examples.txt").read_text()
    assert process.stdout == expected
    assert "changed-input solutions: checked" in process.stdout


def chapter14_python(text):
    """Extract the hand-copy implementation from its exact numbered section."""
    section = text.split("\n## 14.3 ", 1)[1].split("\n## 14.4 ", 1)[0]
    blocks = re.findall(r"^```python\n(.*?)\n```$", section, re.M | re.S)
    return "\n\n".join(blocks)


def test_copied_chapter14_definitions_match_the_fixed_source():
    text = (ROOT / "tutorial/14_tokenization_from_scratch.md").read_text()
    section = text.split("\n## 14.3 ", 1)[1].split("\n## 14.4 ", 1)[0]
    constants_block = section.split("\n### Constants and the pre-tokenizer\n", 1)[1].split("\n### The two primitive operations\n", 1)[0]
    training_block = section.split("\n### Training\n", 1)[1].split("\n### Encoding\n", 1)[0]
    assert "class _Symbol(" in constants_block and "class BPETokenizer:" not in constants_block
    assert "class BPETokenizer:" in training_block and "_word_symbols(w)" in training_block
    copied = ast.parse(chapter14_python(text))
    actual = ast.parse((ROOT / "code/08_bpe_from_scratch.py").read_text())
    for binding in ("SPECIAL_TOKENS", "EOW", "Pair", "Symbols", "_CHUNK_RE"):
        def assignment(tree):
            return next(node for node in tree.body if isinstance(node, ast.Assign)
                        and any(isinstance(target, ast.Name) and target.id == binding for target in node.targets))
        assert ast.dump(assignment(copied)) == ast.dump(assignment(actual)), f"Copied binding drifted: {binding}"
    definitions = {node.name: node for node in actual.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))}
    copied_definitions = [node for node in copied.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))]
    names = [node.name for node in copied_definitions]
    assert names.count("BPETokenizer") == 1, "The copied class must not be redefined by stale snippets"
    assert "_Symbol" in names and "_word_symbols" in names
    for node in copied_definitions:
        assert ast.dump(node) == ast.dump(definitions[node.name]), f"Copied definition drifted: {node.name}"


def test_hand_copied_chapter14_tokenizer_runs_literal_and_prefix_regressions():
    program = chapter14_python((ROOT / "tutorial/14_tokenization_from_scratch.md").read_text())
    module = types.ModuleType("copied_chapter14_tokenizer")
    sys.modules[module.__name__] = module
    try:
        # No source imports or injected helper definitions can rescue missing
        # or incorrectly placed learner-facing code in this assembled program.
        exec(compile(program, "<Chapter 14.3 copied snippets>", "exec"), module.__dict__)
        for text, budget in [("a</w>b", 0), ("<pad>", 4), ("x</w><eos>", 20)]:
            t = module.BPETokenizer().train_from_counts({text: 1}, budget)
            assert (t.pad_id, t.bos_id, t.eos_id, t.unk_id) == (0, 1, 2, 3)
            assert t.unk_id not in t.encode(text)
            assert t.decode(t.encode(text)) == text
            assert t.decode(t.encode(text, add_special=True)) == text
            for prefix in range(len(t.merges) + 1):
                shorter = t.truncated(prefix)
                direct = module.BPETokenizer().train_from_counts({text: 1}, prefix)
                assert shorter.encode(text) == direct.encode(text)
                assert shorter.decode(shorter.encode(text)) == text
            assert t.encode_word_trace(text)[-1][1] == t.encode_word(text)
        t = module.BPETokenizer().train("a</w>b\t<pad>\n", 40)
        assert t.decode(t.encode("a</w>b\t<pad>\n")) == "a</w>b\t<pad>\n"
        assert t.encode("") == [] and t.decode([]) == ""
        assert t.decode(t.encode("☃")) == "<unk>"
    finally:
        del sys.modules[module.__name__]
