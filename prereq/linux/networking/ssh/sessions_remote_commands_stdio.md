# SSH sessions, remote commands and terminal streams

Source02 candidate,2026-10-06. Read [sockets and byte contracts](../units/03_sockets_tcp_udp_and_stream_contracts.md), [identity layers](../units/04_dns_dhcp_tls_and_application_identity.md), Bash argv/quoting and Linux015/016 first. Continue to [keys and server trust](keys_host_identity_agents.md), then the complete forwarding unit. Fictional C is the client; H is the server. No command below was executed and no remote session exists.

## Goals, definitions and mental model

A **session** is a requested shell/command/subsystem channel over an authenticated SSH transport. A **login shell** supplies a selected interactive environment; an **exec request** supplies remote command text. A **subsystem** such as SFTP is another server-selected service. These requests are account-policy operations, not a universal grant to the host. The client kernel owns C's TCP socket, the server kernel H's accepted socket, and SSH owns channel framing inside them. The remote program owns its stdin/stdout/stderr and exit status.

An **argument vector** is a sequence of local strings; a remote shell command is one string interpreted under a remote grammar. Speak the three transformations separately: local command→local ssh argv→remote command text→remote shell argv. OpenSSH's joining of command arguments does not provide a general remote argv-preservation API. `-N` requests no command, `-T` no pseudoterminal, `-t` a pseudoterminal request and `-n` no input from stdin. Each flag changes a different object. A **PTY** supplies terminal line/echo/signal semantics; it is not a transparent byte pipe by default.

The session control assumes a fresh standalone transport (ControlPath=none or known owned no-existing-master setup), strict host trust, batch authentication and only four fixed command forms. It neither executes a shell nor parses arbitrary quoting, variables, keys or PTY state. Command output is a worked literal prediction. Real authentication, transport/channel failure, remote status and exact output need their own later observations. Requested PTY/agent flags become operative only for a declared allowed session; the agent also needs a separately available forwardable socket at that later setup stage. PTY=yes is the explicitly forced/allowed template with valid metadata, not a simulation of automatic single-t/isatty behavior; -N or refused authentication has no such session in this subset. remoteExit0/7 is a separate raw declared wrapper/completion outcome, not inferred as the normal printf exit status; template bytes are not total PTY/channel bytes. The TCB includes both shells, SSH implementations, host/user identity policy, remote program and supervisor; an unexpected remote environment can invalidate a locally plausible command.

## Argument and stream recipe vocabulary

```text
ssh -T -p 2222 -o ControlPath=none -o BatchMode=yes -o StrictHostKeyChecking=yes reader@HOST 'printf "%s" "two words"'
ssh -N -T -o ControlPath=none reader@HOST
```

`-p` chooses the SSH port; `-o` supplies a named client option; BatchMode excludes interactive authentication prompts, and StrictHostKeyChecking=yes requires the declared trusted server identity rather than silently learning it. reader@HOST selects account/host placeholders, not credentials. ControlPath=none prevents inherited transport reuse; strict requested settings alone do not force a new handshake through an existing master. The first final argument preserves quote characters for the remote shell. The second recipe requests transport without a command/PTY and disables sharing. Neither recipe is a runtime instruction to this agent. Server-side authorization and endpoint readiness remain required.

## Worked cases

### SS-01 — A command with one space-containing operand

Local shell removes outer single quotes around `printf "%s" "two words"`, leaving one command-text argument. The remote string preserves its inner double quotes; under the declared ordinary shell grammar, remote argv is printf, %s, two words. The exact modeled output contains the space and no newline because the format contains no newline.

| Boundary | Declared representation | Owner |
| --- | --- | --- |
|Local argv |One remote-command element |C shell |
|Wire/channel command |printf "%s" "two words" |C SSH |
|Remote argv |printf /%s /two words |H shell |
|Output bytes |two words |H printf fixture→SSH→C |

Now pass printf, %s and two words as separate local ssh arguments. Joining produces `printf %s two words`, remotely splitting the data into two operands; repeated format yields twowords. Both transport paths can work while semantics differ. Record the actual intended grammar/bytes rather than judging correctness from exit0 alone.

### SS-02 — Expansion occurs in the selected shell

Declare C TOKEN=LOCAL and H TOKEN=REMOTE. A local double-quoted string containing `$TOKEN` expands at C before SSH sees it. Preserving a literal variable reference in command text lets H's shell expand it under the stated environment instead. Values are synthetic constants; the control reads no environment or secret.

| Fixed form | Value entering remote program | Failure risk |
| --- | --- | --- |
|Locally expanded |LOCAL |Remote intention replaced before transport |
|Remote-expanded literal |REMOTE |Unreviewed H environment changes meaning |
|Fixed quoted operand |two words |Only this bounded literal grammar supported |

An untrusted string containing quotes, substitutions or shell operators is outside the control. No general escaping function is supplied. Design a reviewed remote executable plus bounded structured stdin protocol for arbitrary data, and teach its parser/ownership before sending it.

### SS-03 — Stdin and PTY are independent choices

Declare a remote program consumes one fixed input record and writes a framed response. `-T` keeps a no-PTY byte channel; it does not remove stdin. `-n` supplies no caller stdin, so a program requiring that record can fail even though host/user authentication succeeds. `-N` starts no remote program at all.

With a PTY, the selected terminal settings can process newlines/echo and route terminal signals. A server commonly arranges the PTY streams differently from separate channel stdout/stderr; exact behavior requires its frozen setup. Do not apply the no-PTY body oracle to an uninspected terminal path. A readable prompt or local Ctrl+C is not proof the complete remote process tree was collected; Linux016's session/process ownership and the supervisor contract still matter.

### SS-04 — Remote status and uncertain interruption

A fixed remote program returns7 after writing an error prefix; ssh reports that status under a completed exec-channel exchange. A transport interruption produces its own diagnostic/status, often255; an actual program can itself return255, so that number alone does not identify the layer. Retain channel/program stage, stdout/stderr prefix, raw status and collection result.

A lost connection after request bytes were sent leaves remote execution/completion uncertain. Retrying an effectful command may duplicate effects. Caller-side cancellation is not a universal kill guarantee for all remote descendants. Define operation identity, remote supervision, deadline and recovery before treating retry as safe. This finite session model has no process scheduler or effectful command implementation.

## Prediction, debugging and design exercises with solutions

**P1:** Single command-text argument preserves quotes around two words: remote data operands? **Solution:**one operand `two words` under this exact grammar. The local argv excludes its outer quotes but retains the remote quote characters.

**P2:** `-N -T` with stdin data: will a remote shell read it? **Solution:**no remote command/shell was requested by this fixture. -T concerns PTY only; it is not the cause of no shell.

**D1:** An exact-byte assertion failed only under a PTY. **Solution:**inspect actual terminal processing/stream arrangement and program behavior; no-PTY framing expectations cannot simply carry. Use a reviewed byte channel if exact binary/record semantics are required.

**D2:** A status255 is labeled definite authentication denial. **Solution:**status alone is insufficient; preserve transport/channel/remote-program diagnostics and partial bytes. A program may return the same value, and an interrupted operation can have unknown completion.

**G1:** Carry arbitrary JSON data remotely. **Solution:**choose an owned reviewed program and bounded stdin framing/schema, separate data from shell command construction, freeze UTF-8/length/error/deadline behavior and retain partial failures. The four command forms are not a universal safe shell-encoding library.

**G2:** Design session cleanup evidence. **Solution:**register local child/socket/channel and remote supervised operation identity, stop admission, collect exact owned actors, retain first and cleanup errors, and verify actual closure. Describe what cannot be learned after a transport loss; do not report all remote work stopped from a local close alone.

## Checkpoint and source limits

Translate one local argv into remote command text/argv by hand, name stdin/PTY owners and distinguish status from response semantics. All four cases have request/return channel owners but no live login or packet observation. Use [ssh(1)](https://man.openbsd.org/ssh.1) for selected current upstream interfaces and [the code guide](../guides/CODE_READING.md) for the finite session API. Moving manuals are not a pinned Linux package. Controls follow all four worked cases; native behavior remains a separate future gate.
