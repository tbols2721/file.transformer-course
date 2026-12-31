# Explained solutions: tokenizer builder part 8

Attempt the problems in [Part 8](../00_tokenizer_build_8_measure_and_transfer.md) before reading this file.

Training on `xyxy xyxy` learns useful xy and xyxy structure. Held-out `xyxy!` has five ASCII bytes and encodes into two tokens: a learned xyxy payload and an exclamation byte. Its BPT is 5/2 = 2.5. Training on `abcd abcd` learns different patterns; the same held-out string remains five byte tokens, so BPT is 5/5 = 1. Both round trips succeed.

The first model is more token-efficient on this one preselected string. There is no language-model accuracy measurement in the experiment. We have not trained a predictive model, chosen an evaluation population, or measured a downstream task. Calling the tokenizer “better” without specifying the metric and population would overstate the evidence.

For the independent project there is no single correct corpus or BPT. The required evidence is your pre-run prediction, the changed input records and their boundaries, deterministic saved models, identical held-out evaluation text, raw outputs, failure cases, and a causal explanation. Keep disagreement with your prediction: it is evidence for improving the next hypothesis, not an error to erase from the log.

[run here], from the repository root:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/tokenizer_build/examples.py --unit exercise8
```

Observed output:

```text
'xyxy xyxy' -> (5, 2, 2.5)
round trip: True
'abcd abcd' -> (5, 5, 1.0)
round trip: True
```
