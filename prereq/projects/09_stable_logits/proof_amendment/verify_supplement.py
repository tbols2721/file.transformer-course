"""Verify the explicit proof-only delta; execute no numerical algorithm."""
import difflib
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent
OLD_SHA = "ef022a78678191b7b1708d4724b60d009f68d8350f24ef3cd10acdb96045bcfa"
NEW_SHA = "2eb75d0f508c2fe55ba9276c8b25af8445e4cf49a1c17c256991115a7535993f"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    supplement = json.loads((HERE / "supplement.json").read_text())
    assert supplement["old_source_sha256"] == OLD_SHA == digest(HERE / "source_before.txt")
    assert supplement["new_source_sha256"] == NEW_SHA == digest(SOURCE / "lesson073.md")
    assert digest(HERE / "proof_only.diff") == supplement["exact_diff_sha256"]
    old, new = (HERE / "source_before.txt").read_text(), (SOURCE / "lesson073.md").read_text()
    difference = "".join(difflib.unified_diff(old.splitlines(keepends=True), new.splitlines(keepends=True),
                                           fromfile="held-review-input/lesson073.md", tofile="proof-amended/lesson073.md"))
    assert difference == (HERE / "proof_only.diff").read_text()
    for name, expected in supplement["unchanged_artifacts_sha256"].items():
        assert digest(SOURCE / name) == expected, name
    pattern = r"```python-stage\n(.*?)\n```"
    assert re.findall(pattern, old, re.S) == re.findall(pattern, new, re.S)
    historical = json.loads((SOURCE / "evidence073.json").read_text())
    assert historical["source_sha256"]["lesson073.md"] == OLD_SHA
    assert supplement["numerical_reruns"] is False and supplement["old_outcomes_rehashed"] is False
    print("PASS:073 exact proof-only delta; unchanged code/settings/records; no numerical rerun or outcome rehash.")


if __name__ == "__main__":
    main()
