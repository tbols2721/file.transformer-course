# Persist intent, recover uncertainty, preserve operation identity

This lab adds a real local persistence mechanism to the harness course. It uses two SQLite databases and a toy counter tool. Read [lesson 002](../../lessons/002_persistence_retries_and_idempotency.md) and the [protocol](PROTOCOL.md). The earlier [state-machine simulator](../01_state_machine/README.md) explains the model/controller boundary; neither project is a real LLM adapter.

From the workspace root:

```console
python3 -B harness/projects/02_recovery/recovery.py
python3 -B harness/projects/02_recovery/test_recovery.py
python3 -B harness/projects/02_recovery/verify.py --check
```

The demo creates and removes only a new temporary lab. It adds seven under ID `first`, adds five under `second`, and retries `first`. Receipts are seven, twelve, and seven; the counter is twelve with two effects. Seeing the old receipt on retry is correct. A request's historical result and the current system state answer different questions.

The tests create disposable owned directories. Seven workers terminate abruptly at named boundaries, and four competing workers exercise duplicate requests. No root, network, model credentials, or package installation is required. Python 3.12+ and SQLite 3.37+ are prerequisites; the recorded run uses system Python 3.12.3 and SQLite 3.45.1. The Python 3.14 course environment can execute the project, but its runtime identity will differ from the canonical saved record.

Files: [implementation](recovery.py), [tests](test_recovery.py), [verifier](verify.py), actual report (not included in public edition), and saved record (not included in this public edition). The project deliberately exposes intermediate states and includes two defective controls. Read the limits before extending it to any tool that affects files, processes, or services. A call ID only prevents duplicate effects when the effect owner enforces the corresponding contract atomically.
