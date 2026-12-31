# Read the book through SSH and diagnose each boundary

Source02 candidate,2026-10-06. Read sessions, host trust, L/R/D, lifecycle and NET-D before this applied casebook. The actual book-opening guide (not included in public edition) was fully read as a dated input; it remains unchanged by this author. This reading replaces personal login/path details with symbolic READER/HOST/BOOK_ROOT. No server, tunnel, browser endpoint or command is started.

## Objects, arguments and prerequisites

C is the computer running the reader's browser and local SSH client; H is the book computer running the SSH server and loopback HTTP helper. Local127.0.0.1 in the browser/listener refers to C; target 127.0.0.1 in -L refers to H's destination connector. The existing helper source binds127.0.0.1 and serves repository files; that source inspection is not a live readiness observation. SSH host/user trust must already be established through the intended authorized account; book serving cannot create it.

There are three independent connections: C browser→C forward listener, C SSH→H SSH transport, H SSH-side connector→H HTTP server. HTTP scheme/resource/body and browser notes add further layers. Notes stay in the browser creating them, not automatically in the served repository or another computer's browser. Read accepted status separately from staged candidates; merely opening a file does not make a lesson accepted.

Hypothetical source recipes, never executed:

```text
ssh READER@HOST
BOOK_ROOT/.venv/bin/python -B BOOK_ROOT/textbook/serve.py --port 8765
ssh -N -T -o ControlPath=none -o ExitOnForwardFailure=yes -L 127.0.0.1:8765:127.0.0.1:8765 READER@HOST
```

The second line belongs **inside** the remote session, using the authorized existing environment/helper path. Python -B avoids bytecode-cache writes; --port chooses the helper listener. The third belongs in a second terminal on C: -N no command, -T no PTY, ControlPath=none no shared master, ExitOnForwardFailure setup gate, -L explicit C listener/H target. H-side command/server lifetime and C-side tunnel lifetime are separately owned. Real readiness/output are absent here.

## Worked cases

### SB-01 — Complete request and response with two loopbacks

Assume the owned H server is ready at H127.0.0.1:8765 and strict SSH trust/user policy passed. C listens127.0.0.1:8765. BrowserC51000→C8765 triggers the forward; C52000→H22 is the SSH carrier; H53000→H8765 opens the HTTP leg. The URL on C is http://127.0.0.1:8765/textbook/index.html.

| Leg /owner | Request | Return evidence needed later |
| --- | --- | --- |
|Browser C |C-loopback51000→C-loopback8765 |Complete expected resource/body |
|SSH C/H |C52000→H22 |Transport/channel readiness, not HTTP health |
|HTTP H |H-loopback53000→H-loopback8765 |Server accepted request/status/body |

Neither endpoint is a router DNAT path. The book port need not be published on an everyday router for this socket relay. Loopback still has eligible local peers and the helper is not a universal confidential-service/authentication design. Exact resource and source version remain explicit acceptance inputs.

### SB-02 — Occupied local port changes only the C endpoint

C8765 is occupied by an unrelated listener. The declared forward cannot obtain it; retain setup failure rather than silently pretending that listener belongs to SSH. Keep H server8765 and choose a separately owned C8766 endpoint:

```text
ssh -N -T -o ControlPath=none -o ExitOnForwardFailure=yes -L 127.0.0.1:8766:127.0.0.1:8765 READER@HOST
```

Browser now uses http://127.0.0.1:8766/textbook/index.html. H target remains8765. Changing only the URL without obtaining that new forward reaches nothing useful; changing H's server port unnecessarily changes a different owner. The forwarding control's book profile supplies these two local-port choices and fixed H8765, with no native listener allocation. Its BOOK-FIXTURE output is a fictional hand marker; target readiness uses a fixed-response premise. It does not validate the actual helper, HTML/resource or book version. Central's actual canonical browser gate must check the complete real resource separately.

### SB-03 — Quiet setup with a missing server or wrong resource

-N -T intentionally produces no remote shell prompt. A quiet tunnel can be ready while H8765 is down, PermitOpen denies the target, HTTP scheme/path is wrong or body is not the expected book. ExitOnForwardFailure covers requested listener/forward setup, not those ultimate application conditions.

| Symptom | Competing boundary | Discriminating future observation |
| --- | --- | --- |
|Cannot bind C8765 |Local setup/ownership |Owned listener status/identity |
|Forward ready, target connect fails |H listener/policy |Channel diagnostic plus H readiness |
|HTTP response wrong |Resource/status/body/cache |Exact URL/source/resource and response |
|Local timeout |Several path/work stages |Both-direction scoped evidence |

Use http for the helper's declared plain HTTP interface; TLS identity concepts remain separately taught for actual HTTPS fixtures. Do not repair the router/firewall or disable host trust from a hand symptom.

### SB-04 — End reading while retaining the correct persistent objects

The session started one H helper and one standalone C tunnel. Close/collect the C tunnel, then stop the H helper that this session owns and leave SSH. If H's helper preexisted, it is not this reader's cleanup target. ControlPath=none prevents inherited-master reuse from confusing which process owns the tunnel.

Book source files and browser notes remain. Notes in browserC are not automatically imported into browserD merely because both read the same server. A future actual lifecycle check must retain statuses/owned child/socket collection and secondary errors; Ctrl+C intent alone is not an observed cleanup receipt. Preserve a failed attempt and its partial resource request before a corrected second attempt.

## Exercises and complete solutions

**P1:** C8766→H8765: whose address appears in the browser? **Solution:**C127.0.0.1:8766. The -L target address is H127.0.0.1:8765; these are different contexts.

**P2:** Tunnel setup succeeds while H helper is down: accepted HTTP body? **Solution:**none established. Setup is earlier than destination connection, HTTP receipt/status/body and canonical lesson acceptance.

**D1:** A missing remote prompt with -N is called a login hang. **Solution:**no command was requested. Inspect intended forward setup/transport, not a shell prompt that the recipe intentionally omits.

**D2:** Local occupied port is fixed by changing H's server to 8766. **Solution:**wrong owner. Choose free owned C listener8766 while retaining H8765 and update C's URL; still verify actual setup/readiness/body in a released run.

**G1:** Design scoped book-access evidence. **Solution:**bind dated guide/helper/source, actual host/user trust, listener/transport/target identities, URL/scheme/resource, full response and forbidden/invalid controls. Browser note persistence and accepted-delivery inventory are separate observations, not inferred from transport.

**G2:** Design cleanup/retry ownership. **Solution:**record which server/tunnel existed and which this session acquired; use standalone ControlPath=none or an explicitly designed master ledger. Stop/collect only owned processes, preserve first failure/partials/cleanup errors and retest the exact corrected path. No credentials, proxy settings or real host mutation are authorized here.

## Checkpoint

Draw the three legs, explain alternative8766 and setup≠HTTP/body, and name every cleanup owner. This applied reading links the real complete guide while retaining symbolic teaching and finite predictions. Controls follow all cases; actual canonical browser/book behavior belongs to Central's later reviewed source-bound validation, not this authored source.
