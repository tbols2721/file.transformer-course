# Linux mastery laboratory

Read `tutorial/00_linux_mastery.md`. Run from the repository root with its existing
`.venv/bin/python`. No installation is needed. Your generated files and fixtures live
under `work/day0/linux/` only; the author's recorded evidence is in `runs/day0_linux/`.

- `demo.sh`: owned links, permissions, environment, trace, storage and lookup labs.
- `process_demo.py`: synchronized zombie/stop observations and owned-child cleanup.
- `diagnose.py`: controlled PATH, permission and deleted-open-file faults.
- `startup.sh`: startup-file open traces and a new PTY, without dotfile edits.
- `service_demo.sh`: explicitly authorized transient user service/timer lifecycle
  and confined OOM probe. Requires host access to the existing user bus.
- `oom_demo.py`: refuses allocation unless its cgroup memory.max is exactly 512 MiB.
- `path_contexts.sh`: actual Bash/tmux contexts, failed-auth SSH attempt, cron-like
  control; run service_demo.sh first for the actual timer observation.
- `linux_report.sh`: read-only compact report without GPU or secret values.
- `collect.py`: bounded host command/output records; includes GPU telemetry under
  the required lock and timeout. It does not prove per-subcommand status when a
  probe contains a command list; read preserved diagnostics too.
- `drills/`: task/check/solution runner and provenance catalog.
- `check_all.py`, `test_linux_course.py`: reference replay and contract tests.
- `render_evidence.py`: authoring placeholder expansion from exact saved evidence;
  it leaves an already rendered chapter unchanged.

Run checks without modifying repository-wide pytest cache:

```bash
OMP_NUM_THREADS=4 .venv/bin/python -m pytest -q -p no:cacheprovider code/day0/linux/test_linux_course.py
OMP_NUM_THREADS=4 .venv/bin/python code/day0/linux/check_all.py
```

Recorded results appear in the course report. The host service demonstrations are
not run by pytest; their separate evidence includes actual OOM and cleanup. No
sudo/apt invocation, persistent service installation, real-home edit, container
launch or privileged storage/network operation belongs to these scripts.
