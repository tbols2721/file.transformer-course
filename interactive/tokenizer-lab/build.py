"""Deterministically embed canonical Python traces and checked source annotations."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
LAB = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code/tokenizer_build"))
from trace import PRESETS, export_trace


def products():
    annotations = json.loads((ROOT / "code/tokenizer_build/annotations.json").read_text())
    for region in annotations.values():
        lines = (ROOT / "code/tokenizer_build" / region["file"]).read_text().splitlines()
        for line in region["lines"]:
            assert lines[line["number"] - 1] == line["code"], "stale source annotation"
            assert hashlib.sha256(line["code"].encode()).hexdigest() == line["statement_sha256"]
    presets = [export_trace(training, heldout, budget, label)
               for label, training, heldout, budget in PRESETS]
    data = {"presets": presets, "source_sha256": presets[0]["source_sha256"],
            "snippets": {name: entry["lines"] for name, entry in annotations.items()}}
    embedded = json.dumps(data, ensure_ascii=True, separators=(",", ":")).replace("<", "\\u003c")
    html = (LAB / "source/shell.html").read_text()
    for marker, content in (("STYLE", (LAB / "source/style.css").read_text()),
                            ("DATA", "const DATA = " + embedded + ";"),
                            ("MODEL", (LAB / "source/model.js").read_text()),
                            ("APP", (LAB / "source/app.js").read_text())):
        assert html.count(f"/* {marker} */") == 1
        html = html.replace(f"/* {marker} */", content)
    return {LAB / "tokenizer-lab.html": html,
            LAB / "fixtures/presets.json": json.dumps(presets, ensure_ascii=True, indent=2) + "\n"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for path, content in products().items():
        if args.check:
            if not path.exists() or path.read_text() != content:
                raise SystemExit(f"Stale generated file: {path.relative_to(ROOT)}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        print(("Verified " if args.check else "Built ") + str(path.relative_to(ROOT)))


if __name__ == "__main__":
    main()
