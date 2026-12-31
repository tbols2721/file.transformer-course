# Transformer reconstruction notebooks

These twelve IPython notebooks teach you to build an original-style post-normalization encoder–decoder in NumPy, including its complete manual backward graph, loss, optimizer and generated-prefix search. You can study a component, write it yourself and compare a complete visible solution. The final capstone gives you six separate reconstruction attempts and declares its graders before its solutions.

Start with the mathematics before implementation. You should be able to explain vectors, dot products, matrices and tensor axes ([linear algebra](../../../lessons/03_linear_algebra/021_vectors_and_shapes.md), [tensor shapes](../../../lessons/03_linear_algebra/030_tensors_shapes_and_contractions.md)); read exponentials, logarithms, sums and indices ([algebra](../../../lessons/02_algebra/014_exponentials_and_logarithms.md)); apply the [multivariable chain rule and reverse mode](../../../lessons/05_calculus/046_multivariable_chain_rule_and_reverse_mode.md); and write [Python functions](../../../lessons/04_python/034_functions_scope_and_contracts.md) using [NumPy broadcasting and reductions](../../../lessons/07_scientific_python/062_broadcasting_reductions_and_matrix_derivatives.md). Each notebook then teaches its local notation, mental model, worked examples, exercises and complete answers. If a prerequisite feels uncertain, follow its link and return; the [course map](../../../COURSE_MAP.md) supplies the larger mathematics-first route.

| Notebook | What you reconstruct and inspect |
|---|---|
| [00 — Reconstruction map](00_reconstruction_map.ipynb) | Full architecture, axes, parameter ownership and symbolic original-width inventory |
| [01 — Tokens, shapes, embeddings, positions](01_tokens_shapes_embeddings_positions.ipynb) | IDs, a scoped BPE example, scaled lookup, sinusoidal positions and scatter-add derivatives |
| [02 — Softmax and attention Jacobians](02_softmax_attention_jacobians.ipynb) | Stable probabilities, scaled dot products, hand derivatives and numerical checks |
| [03 — Heads, padding and causal masks](03_heads_padding_causal_masks.ipynb) | Split/join axes, permitted attention edges, key padding and future exclusion |
| [04 — Residual, FFN, post-norm, dropout](04_residual_ffn_postnorm_dropout.ipynb) | Branch addition, featurewise normalization, ReLU FF and fixed sampled dropout reverse |
| [05 — Configurable encoder–decoder forward](05_configurable_encoder_decoder_forward.ipynb) | Layer-by-layer forward assembly, shifting, cache ownership and guarded tied weights |
| [06 — Whole-graph backward and audits](06_whole_graph_backward_and_audits.ipynb) | Reverse every residual, cross-memory and shared-table path; directional/coordinate audits |
| [07 — Token loss, smoothing and tying](07_token_loss_smoothing_and_tying.ipynb) | Valid-token means, separate target masks, soft labels and one canonical parameter bank |
| [08 — Adam, schedule, dropout and resume](08_adam_schedule_dropout_and_resume.ipynb) | Moment updates, warm-up/inverse-square-root rates and exact caller-owned continuation |
| [09 — Frozen training and diagnostics](09_frozen_training_and_diagnostics.ipynb) | Declared data roles, explicit training, teacher/generation metrics and the retained weak result |
| [10 — Greedy, beam, EOS and failures](10_greedy_beam_eos_and_failures.ipynb) | Prefix expansion, raw log scores, length ranking, stopping and search counterexamples |
| [11 — Reconstruction capstone and controls](11_reconstruction_capstone_and_controls.ipynb) | Your encoder/decoder/whole-model attempts, graders, worked forward/backward and fault witnesses |

For a first pass, work 00→11 in order. Within each notebook: read the equations aloud, predict shapes and values, run the worked example, attempt an exercise before opening its solution, and explain the assertion in words. For personal reconstruction, make a notebook copy, complete capstone attempts A–F, enable their `learner_*` slots and rerun the pre-solution graders. Keep a short record of which code you wrote, which earlier primitives you reused and which checks you ran. An unfilled attempt prints **UNATTEMPTED**; ordinary Run All checks the supplied solution and never claims you implemented it.

For a focused second pass, use 01–04 to derive primitives,05–07 to trace the complete forward/backward/loss graph,08–10 to connect learning and decoding, then 11 to reassemble without peeking. Source reuse is visible: `reuse_stage` displays the precise earlier notebook, cell ID and code before executing exported definition cells. It does not run previous training cells. Expand those panels when you need the underlying primitive; `reference.py` is a generated convenience mirror whose source-cell hashes are in `reference_provenance.json`, rather than a prerequisite black-box model import. The [API/cache contract](API.md) names every signature, axis and cache.

## Launch in the isolated project environment

The notebook environment is `documents/03_transformer/notebooks/.venv`, separate from the course root `.venv`. It is locked by the notebook directory's `pyproject.toml` and `uv.lock` (Python 3.14.8, NumPy 2.5.3 in the verified environment). No activation is necessary. The current installation already includes the project-prefix kernel named `transformer-reconstruction`, displayed as **Transformer reconstruction (project Python 3.14)**.

From the repository root `/home/learner/file.oai`, launch:

```bash
documents/03_transformer/notebooks/.venv/bin/python documents/03_transformer/notebooks/launch_notebooks.py
```

For a terminal session where you want to open the printed local URL yourself:

```bash
documents/03_transformer/notebooks/.venv/bin/python documents/03_transformer/notebooks/launch_notebooks.py --no-browser
```

From the notebook directory, the equivalent is:

```bash
.venv/bin/python launch_notebooks.py
```

The launcher validates the kernel's exact interpreter, puts project `.venv/share/jupyter` first in `JUPYTER_PATH`, serves the course repository and opens JupyterLab initially at notebook00. Serving the repository lets the relative mathematics and course links resolve. It binds the server to 127.0.0.1. It writes no global kernelspec or configuration. Use `--check` to inspect the selected paths without starting a server; `--port 8890` selects another local port. Stop the foreground server with Ctrl-C and follow Jupyter's shutdown prompt.

If rebuilding the environment after a fresh checkout, run these **from the repository root**, with `uv` already installed:

```bash
uv sync --project documents/03_transformer/notebooks --frozen
documents/03_transformer/notebooks/.venv/bin/python -m ipykernel install --prefix documents/03_transformer/notebooks/.venv --name transformer-reconstruction --display-name 'Transformer reconstruction (project Python 3.14)'
documents/03_transformer/notebooks/.venv/bin/python documents/03_transformer/notebooks/launch_notebooks.py --check
```

`--prefix` stores the kernel in the project environment; do not substitute `--user`. On a relocated checkout rerun that kernel-install command so its absolute interpreter path matches the new location. The course root environment and shell configuration are unchanged.

## Independent startup and verification

Open any numbered notebook with the named project kernel. Choose **Restart Kernel and Run All Cells**: each lesson discovers its notebook path, initializes its own state and imports/executes the exact needed definitions. No earlier live kernel or execution order across notebooks is required. Notebooks06–11 verify `sys.prefix` is the notebook `.venv` in their startup cell. Notebooks00–05 preserve their accepted teaching cells and select the same named project kernel; the fresh-kernel QA runtime probe verifies the actual interpreter and prefix for all 12. A wrong-kernel failure means choose the named project kernel and restart; installing extra packages in the root environment would not select the right interpreter.

Fresh-kernel QA is also available from the repository root:

```bash
documents/03_transformer/notebooks/.venv/bin/python documents/03_transformer/notebooks/execute_notebooks.py 11_reconstruction_capstone_and_controls.ipynb --cwd root
```

Omit the filename to check all 12. Use `--cwd notebook` or `--cwd /tmp` to check independent path discovery (the QA runner supplies the explicit notebook-directory hint for external cwd). The runner starts a real fresh IPython kernel for each notebook; checks the actual executable, prefix, Python and NumPy; and requires every original nonempty code cell to finish without errors. Ordinary QA does not overwrite notebooks or records. `--write` explicitly retains successful outputs; `--record path.json` explicitly writes source/output hashes and observed cell results. Saved `*kernel_execution.json` receipts and `notebook_verification.json` document the delivered executions; `verify_notebooks.py` checks links, cell exports, source hashes, named-kernel metadata and retained outputs.

If launching a notebook from an unrelated directory by another method, set `TRANSFORMER_NOTEBOOK_DIR` to the absolute notebook directory before starting its kernel. Repository-root and notebook-directory startup discover the location directly; external startup requires that hint. These are path-discovery conditions, separate from selecting the correct interpreter.

## What the results establish

This is a teaching reconstruction of the stated mechanisms. Tiny arrays keep calculations inspectable; actual six-layer tests use small width. Original D512/H8/F2048/depth6 is a symbolic parameter-shape/count audit, not an original-scale trained model. No WMT preprocessing/download, BLEU recreation or translation-quality result is claimed.

The frozen [notebook demonstration protocol](DEMO_PROTOCOL.md) and record (not included in public edition) deliberately preserve a weak variable-length reversal result: train teacher CE 2.196→1.477, test teacher 31/108 tokens, greedy 0/24 exact sequences and 0/24 EOS completions. Falling training loss and valid derivatives did not establish successful generation. Notebook09 replays its declared computation and explains provenance; notebook11 reads the saved record and performs only one separate illustrative update, without extending the principal budget. The separately accepted successful fixed-length paper study (not included in public edition) has different conventions and settings; read its [source/deviations](../SOURCE.md) and [tutorial](../TUTORIAL.md) as separate evidence. A supplied-solution execution, your finite learner-grader pass and personal mastery are three different claims.
