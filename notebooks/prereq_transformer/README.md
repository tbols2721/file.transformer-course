# Transformer reconstruction companion

These **12 notebooks are byte-for-byte copies**, including original cell metadata and saved outputs, from [prereq/documents/03_transformer/notebooks](../../prereq/documents/03_transformer/notebooks/README.md). OpenAI Astra and Sol-6.1 authored them in `~/file.oai` on the DGX Spark, 2026-10-03..06. Provenance and hashes (local/historical artifact omitted) identify every copy. They build a small original-style post-LN encoder–decoder in NumPy, with manual reverse mode. Our Chapter 15 instead develops a decoder-only model and compares with PyTorch.

The helper, frozen result, protocol, API guide and environment files are also copied. `execute_notebooks.py` comes from the same directory with only a provenance comment, corrected repository-root depth and the required four-thread limit. No notebook was converted, rewritten or saved after local execution.

| Notebook | Main chapters | Why use it |
|---|---|---|
| [00 reconstruction map](00_reconstruction_map.ipynb) | 7–9 | Axes, architecture and ownership; original-width counting is symbolic |
| [01 tokens/embeddings/positions](01_tokens_shapes_embeddings_positions.ipynb) | 7–9, 15; also 14 | Scaled lookup, sinusoidal positions and scatter-add reverse |
| [02 softmax/attention](02_softmax_attention_jacobians.ipynb) | 8–9, 15 | Stable probabilities, Jacobians and numerical checks |
| [03 heads/masks](03_heads_padding_causal_masks.ipynb) | 7–9, 15 | Split/join axes, padding and causal exclusion |
| [04 residual/FFN/postnorm/dropout](04_residual_ffn_postnorm_dropout.ipynb) | 7–9, 15 | Branch derivatives, normalization and stored dropout masks |
| [05 encoder–decoder forward](05_configurable_encoder_decoder_forward.ipynb) | 7–9 | Assemble layers, shifted inputs and tied parameter banks |
| [06 whole-graph backward](06_whole_graph_backward_and_audits.ipynb) | 8–9, 15 | Reverse cross-attention memory and shared paths; audit coordinates |
| [07 loss/smoothing/tying](07_token_loss_smoothing_and_tying.ipynb) | 8–9, 15; also 10 | Valid-token means, target masks and canonical parameter ownership |
| [08 Adam/schedule/resume](08_adam_schedule_dropout_and_resume.ipynb) | 9, 15; also 10, 18 | Moments, schedule and exact continuation state |
| [09 frozen training/diagnostics](09_frozen_training_and_diagnostics.ipynb) | 9, 15; also 10, 23 | Distinguish teacher loss from generated-sequence success; local exact replay fails below |
| [10 greedy/beam/EOS](10_greedy_beam_eos_and_failures.ipynb) | 9, 15; also 10 | Search scores, stopping and counterexamples |
| [11 reconstruction capstone](11_reconstruction_capstone_and_controls.ipynb) | 7–9, 15 | Write your own components, run pre-solution graders, inspect fault witnesses |

Work 00→11 for the complete route. First repair gaps through the [prerequisite bridge](../../prereq/README.md). Predict values and shapes, run a worked example, close its solution and reconstruct a changed example. Default Run All checks supplied solutions. `UNATTEMPTED` learner slots mean you have not completed the capstone yourself.

## Environments and execution

Commands below run from the **repository root**. The copied project requests Python >=3.14,<3.15 and pins NumPy 2.5.3. On a machine with Python 3.14, the intended locked setup is:

```bash
UV_CACHE_DIR=/tmp/oai-uv-cache uv venv --python 3.14 notebooks/prereq_transformer/.venv
UV_CACHE_DIR=/tmp/oai-uv-cache uv sync --project notebooks/prereq_transformer --locked
```

The 3.14 install is **unverified here**; no local 3.14 interpreter was found. Do not run this over an existing fallback environment without first choosing which environment you want to keep.

**Verified local fallback:** CPython 3.13.5 and the existing root venv's NumPy 2.5.3/Jupyter packages. This is a borrowed dependency environment, not the locked 3.14 project. The separate prefix satisfies the notebooks' own kernel-prefix assertions. No new package was installed:

```bash
UV_CACHE_DIR=/tmp/oai-uv-cache uv venv --python .venv/bin/python --system-site-packages notebooks/prereq_transformer/.venv
export PYTHONPATH="$PWD/.venv/lib/python3.13/site-packages"
export TRANSFORMER_NOTEBOOK_DIR="$PWD/notebooks/prereq_transformer"
export OMP_NUM_THREADS=4
notebooks/prereq_transformer/.venv/bin/python notebooks/prereq_transformer/execute_notebooks.py 11_reconstruction_capstone_and_controls.ipynb --cwd root
```

The explicit `PYTHONPATH` is required: `--system-site-packages` alone does not inherit another venv's packages. That path is specific to this verified 3.13 workstation; recheck versions on another machine. Keep these exports in your current terminal, not shell startup files. For the locked 3.14 route, omit this borrowed `PYTHONPATH` and use its installed dependencies.

To open interactively after either setup, register a kernel **inside this project's prefix**, then launch Jupyter with that prefix first in its search path:

```bash
notebooks/prereq_transformer/.venv/bin/python -m ipykernel install --prefix notebooks/prereq_transformer/.venv --name transformer-reconstruction --display-name 'Transformer reconstruction (local project)'
JUPYTER_PATH="$PWD/notebooks/prereq_transformer/.venv/share/jupyter" notebooks/prereq_transformer/.venv/bin/python -m jupyterlab --ServerApp.ip=127.0.0.1 --ServerApp.root_dir="$PWD" notebooks/prereq_transformer/00_reconstruction_map.ipynb
```

Select that kernel and restart before Run All. Kernel registration was checked locally; interactive browser launch is **unverified**. The QA runner uses temporary kernel specs, executes fresh kernels and writes no notebook outputs unless explicitly given `--write`; do not use `--write` on these provenance copies. An optional `--record runs/your_run.json` saves new evidence separately. Omit filenames to attempt all notebooks; that currently stops at 09. Run 10 and 11 explicitly afterward.

## Local results and retained limits

On 2026-10-06, fresh-kernel execution passed 00–08 and 10–11 on Python 3.13.5 / NumPy 2.5.3. **09 fails** at the assertion comparing the newly computed `trace` and `final_teacher_forced` with `demo_results.json`. The protocol-hash assertion immediately before it passed. This is a failed exact historical replay, not a successful all-notebook check; the precise numerical/platform cause remains unverified. The original frozen record and all notebook bytes remain unchanged. See first run (local/historical artifact omitted), 10–11 run (local/historical artifact omitted), and 10–11 cell evidence (local/historical artifact omitted).

The retained historical weak variable-length result is distinct from the successful fixed-length parent study (not included in public edition). It is not WMT training or a BLEU reproduction. Passing code and gradient assertions does not establish translation quality or learner mastery.

Some prose links inside these unchanged notebooks use the original directory depth (for example `../../../lessons/...` or `../REPORT.md`) and will not resolve from this copy. Use the [original notebook reading route](../../prereq/documents/03_transformer/notebooks/README.md), [course map](../../prereq/COURSE_MAP.md), parent report (not included in public edition), and [Transformer tutorial](../../prereq/documents/03_transformer/TUTORIAL.md) for those readings. Executable cell dependencies are local to this copied directory; the relocation was tested without changing cells.
