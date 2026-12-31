# Capstone lab notebook

## Session identity
- Date, machine, shell, repository revision (or source archive hash):
- Python, torch, CUDA runtime, driver, GPU:
- Data path, provenance, license, SHA256, train/validation/test split:
- Starting Brev credit, quoted hourly rate, maximum authorized spend:
- Planned stop time, backup destination, recovery command:

## Before each run
- Question and prediction:
- Exact command and configuration path:
- Parameter count; trainable count; tokenizer and vocabulary:
- Micro-batch, context, accumulation, ranks, tokens per update:
- Peak LR, warmup, schedule, seed:
- Planned updates, estimated time, cost and stop conditions:
- Mental model: input -> process -> device -> output:

## Observations (append; do not overwrite)
| Timestamp | Step/epoch | Train loss | Validation loss/NLL | tok/s | Memory | Credit | Action/reason |
|---|---:|---:|---:|---:|---:|---:|---|
| | | | | | | | |

- Expected output source and actual output differences:
- Failure, first causal evidence, one changed variable, fresh run name:
- Model FLOPs/token formula, peak denominator, MFU calculation:
- Checkpoint names, steps, verified backup paths:

## Run A
- Three LR results and selected LR:
- Scaling heuristic and arithmetic:
- Data exposure vs unique corpus size; overfitting evidence:
- Eager/SDPA/compiled timing method and warmup exclusions:
- Figure and throughput CSV:

## Run B
- Preparation manifest and split identity:
- Smoke elapsed seconds / completed steps; predicted hours:
- Spark/Brev choice and reason:
- Daily/hourly checks and credit at 60k:
- Resume boundary and batching discontinuity:
- Five averaged checkpoint steps:
- newstest2014 BLEU, full sacrebleu signature, beam, alpha, casing:
- Five source/hypothesis/reference examples with error notes:

## Run C
- Base model revision, cache path, format and target task:
- Training/held-out separation, assistant-only mask:
- Trainable fraction, peak allocated and reserved bytes:
- Before/after exact JSON pass count out of ten and failures:
- Epoch choice, LR decision, merge error and exported path:

## Final results
| Run | Actual params | Trainable params | Token unit/count | Steps | Wall time | Rental cost | Final metric |
|---|---:|---:|---|---:|---|---|---|
| A small | | | characters / | | | $0 | validation CE |
| A medium | | | characters / | | | $0 | validation CE |
| A large | | | characters / | | | $0 | validation CE |
| B | | | target subwords / | | | | test BLEU/signature |
| C | | | supervised subwords / | | | $0 | JSON pass /10 |

## Reflection
- What happened in one optimizer update?
- Which prediction was wrong, and what evidence changed my view?
- What is comparable across rows, and what is not?
- What did I reproduce from the paper, and what differs?
- One next experiment, hypothesis, budget, and stop condition:
