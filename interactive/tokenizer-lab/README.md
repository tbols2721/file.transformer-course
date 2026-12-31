# Tokenizer Workshop

Open [tokenizer-lab.html](tokenizer-lab.html) directly in a browser. It contains
every fixture, source snippet, explanation, style and control in one offline
file. No server, network connection or dependency installation is needed.

Start with the [eight-part Python builder course](../../tutorial/00_tokenizer_build_1_text_and_bytes.md).
The lab replays actual snapshots from `code/tokenizer_build/core.py`. It does not
execute Python or reimplement BPE in JavaScript. The lessons remain complete
without the lab, including hand calculations and delayed explained exercises.

Choose an example and predict. Step displays the state after the next event;
Back restores the preceding snapshot. Reset restarts the current valid trace
and clears prediction/reveal state. Changing examples clears dependent results.
Training counts overlapping windows, applies non-overlapping replacements and
adds rules. Encoding uses the frozen ranks. Decoding shows payloads, joined
bytes, and strict UTF-8 text in separate events. No automatic playback is used.

Literal `<eos>`, `<bos>` and `</w>` strings are data. This course's explicitly
inserted EOS control is -1; it is not inserted in the lab. That negative control
is an educational interface identity, not a model embedding row.

## Custom input

From the repository root:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/tokenizer_build/trace.py \
  --training 'abababcccc' --heldout 'abcccc' --merges 2 \
  > /tmp/my-tokenizer-trace.json
```

Import the JSON with **Replay your own Python export**. Inputs are bounded to
128 UTF-8 bytes each, 12 merges, 160 events and 512,000 file bytes. The exporter
supports one training record of weight 1. These limits apply together: even
texts within 128 bytes can produce a replay above the file-size budget. The
exporter rejects that replay before writing JSON; shorten either text or reduce
`--merges` and export again. The Python course additionally
supports weighted records with explicit boundaries.

The browser validates types, IDs, payloads, byte spans, pair positions, ranks,
rule history and event order. It does not independently rerun BPE selection or
authenticate the claimed source hash. Use the canonical exporter for custom
traces. Invalid imports preserve a labeled frozen last-valid snapshot; Reset or
choosing another example restores interaction. Imported text is rendered as
text, never evaluated or inserted as HTML. Nothing is saved to learner files.

## Rebuild and verify

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 .venv/bin/python interactive/tokenizer-lab/build.py
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 .venv/bin/python interactive/tokenizer-lab/build.py --check
OMP_NUM_THREADS=4 node interactive/tokenizer-lab/tests/test_model.cjs
OMP_NUM_THREADS=4 node interactive/tokenizer-lab/tests/test_import.cjs
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest code/tokenizer_build -q -p no:cacheprovider
```

The builder validates every source statement against its explanation annotation
and embeds its SHA-256. Python fixtures include every after-event state; the
Node tests compare every view projection, while the browser harness compares
each visible ID and vocabulary count with those projections.

`test_import.cjs` runs the three script blocks of the built `tokenizer-lab.html`
under Node against a stand-in for the page and drives the import handler with
valid, invalid, repeated, stale and long-label files. It checks script state,
the text written to named elements and which controls are disabled. It does not
open a browser, so layout, wrapping of an 80-character label, the native file
picker and screen-reader output are outside what it observes; the browser
harness below covers those. The pytest run above includes both Node tests
(`code/tokenizer_build/test_lab_import.py`) and skips them when Node is absent.

The browser harness uses an existing Playwright package and installed Chrome;
it does not install dependencies or contact a server:

```bash
OMP_NUM_THREADS=4 PLAYWRIGHT_MODULE=/path/to/playwright \
  CHROME_PATH=/usr/bin/google-chrome QA_OUTPUT=/tmp/tokenizer-lab-qa \
  node interactive/tokenizer-lab/tests/qa.cjs
```

Screenshots and transient browser output belong outside the repository.
The [course checks](../../code/tokenizer_build/test_course.py) verify executable
lesson/source parity, exact outputs, cataloguing and deterministic builds.
