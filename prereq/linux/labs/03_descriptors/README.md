# Owned descriptor laboratory

Read [the mechanism and solved exercises](../../lessons/07_descriptors/015_descriptor_references_and_exec_inheritance.md)
and [the frozen acceptance protocol](PROTOCOL.md) first. Python 3.12 on Linux and
Bash 5.2 are the observed target; only the standard library and installed commands
are needed. No server, root, credential, package install or host change is needed.

From this repository root, run the fixed probe with a clean environment:

```text
env -i PATH=/usr/bin:/bin LC_ALL=C python3 -B linux/labs/03_descriptors/descriptor_lab.py
```

The output is a JSON observation object. It creates only an owned temporary
regular-file directory, pipes and direct child processes, and releases them.
`reads_hex` values 4142/4344/4142 means AB/CD/AB; hex empty string means zero bytes;
`bytes_hex:null` for would-block means no successful byte return, not EOF.
Raw child diagnostics remain evidence even when an expected failure is handled.

After reading the protocol, use the strict source-bound checker:

```text
env -i PATH=/usr/bin:/bin LC_ALL=C python3 -B linux/tools/check_descriptors.py --output /tmp/linux015-new-record.json
```

`--output` must name a new file in an existing directory. Do not reuse historical
receipt destinations. `--check existing.json` verifies the fixed source hashes,
runtime, exact keys/types/semantic fixture observations, then replays the current
trusted fixed probe/tests. It executes owned native code; it is not a passive
hash-only JSON viewer. It accepts no caller-selected executable or fixture input. The caller-selected
JSON receipt input is strictly validated before replay.

`descriptor_lab.py` owns acquisitions through a descriptor context; every launched Popen
child is tracked before the fixed handshake or inspection and is waited or
forcefully terminated/reaped on failure. Only writer-mode children have the
designated writer and close/exit handshake; inspection children simply inspect
the passed owned-file reference and exit. The pure-fork probe has one
owned child and one bounded control pipe. `child_probe.py` only inspects one
explicit owned file or obeys the fixed writer handshake. Its mode/argv are fixed
by trusted probe source. The retained-parent-writer case is deliberately wrong
resource policy and is expected to show would-block after child close.

Failure fixtures include rejected control, missing acknowledgement and missing
owned executable. Timeouts bound normal failure handling, but do not promise a
hard wall-clock deadline, kernel-fault recovery, or supervision of descendants.
Do not copy this small harness as a universal process supervisor.

See the observed evidence and publication limits (not included in public edition).
