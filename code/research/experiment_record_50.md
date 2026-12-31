# Fixed-batch learning diagnostic
Date:
Question: Does a loss-reduction check expose omitted optimizer updates?
Prediction (write before running):
Design: updated vs no-update arms; fixed cyclic tokens; paired seeds 0, 1, 2;
ten updates; config in runs/50/lab_gpt_public/configs/smoke.json.
Threshold: updated final/initial < 0.5; no-update final/initial = 1.

| Seed | Arm | Initial loss | Final loss | Final/initial | Verdict |
|---|---|---|---|---|---|
| 0 | update | | | | |
| 0 | frozen | | | | |
| 1 | update | | | | |
| 1 | frozen | | | | |
| 2 | update | | | | |
| 2 | frozen | | | | |

Command / raw JSON / config and source hashes:
Analysis: Does successful execution separate the arms? What does loss reduction add?
What would change my mind:
Next experiment:
Critique and response:
