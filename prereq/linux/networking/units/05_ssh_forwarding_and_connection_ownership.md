# NET-E — SSH forwarding: listener, connector and resolver owners

Source02 expanded candidate (2026-10-06; full Source01 prose retained). Prerequisites: [sockets](03_sockets_tcp_udp_and_stream_contracts.md), [names/identity](04_dns_dhcp_tls_and_application_identity.md), Bash ownership and [Linux 016](../../lessons/08_job_control/016_process_groups_sessions_and_terminal_ownership.md). Next: [kernel packet policy](06_kernel_forwarding_and_nftables_policy.md). Read the [separate SSH fixture protocol](../labs/SSH_PROTOCOL.md) after the full cases. No SSH process, socket or daemon configuration was created here.

## Learning goals and connection model

An SSH forward carries application bytes inside an authenticated SSH transport. It uses a listening socket on one side and opens a destination socket on the designated side. These are different TCP connections, each with independent tuples/routes/handshakes. A kernel router/NAT instead forwards/transforms packets in an IP path. A fixed SSH forward does not rewrite the original requester's TCP header into the destination connection and does not require kernel IP forwarding merely to relay streams.

Define client C 192.0.2.10 and SSH server H 192.0.2.20 in an isolated hand topology. “Client” means the side initiating the SSH transport, regardless of which side listens for forwarded requests. Port 22 below is a symbolic transport port; the offline fixture specifies 2222. A **channel** carries a stream inside that transport. SSH host-key verification authenticates the server transport endpoint; user authentication authorizes a login/forward request under daemon/account policy. Application authentication and TLS identity remain additional gates.

Read `-L bind:listen:target:port` as “listen on the SSH client's side, then ask the server side to connect to target.” Read `-R bind:listen:target:port` as “request a server-side listener, then have the client side connect to the fixed target.” Read `-D bind:listen` as “client-side SOCKS listener selecting a destination from each supported request.” IPv6 address fields require the documented bracket syntax; a forward string is validated argv, not a shell fragment to interpolate from an arbitrary user.

**Requested** bind is the argument; **effective** bind is what the server policy/kernel actually creates. Server AllowTcpForwarding/DisableForwarding, PermitOpen/PermitListen and GatewayPorts apply at different request stages. Their matching semantics must not be replaced by a general DNS equivalence assumption. A loopback listener remains accessible to appropriate local peers; possession of a port is not application authorization. Shell access can allow an account to create other relays, so a forwarding restriction alone is not total account confinement.

## Translation practice

“Remote forward means H initiated SSH”:C still initiates the SSH transport; remote names listener location. “Both 127.0.0.1 words mean C”: each belongs to the side creating that particular socket. “A listener appeared, so the target is healthy”: setup and later destination connection are separate. “SOCKS implies all browser DNS is remote”: the application request's domain/numeric mode decides this destination lookup; browser/DoH/ambient settings need separate evidence.

## Practical SSH foundations before forwarding

Read the complete branches [sessions and remote commands](../ssh/sessions_remote_commands_stdio.md), [keys/host identity/agents](../ssh/keys_host_identity_agents.md) and [client configuration/ProxyJump](../ssh/client_configuration_proxyjump.md) before using forwarding. Then continue through [L/R/D](../ssh/local_remote_dynamic_forwarding.md), [file transfer](../ssh/sftp_scp_rsync.md), [multiplex lifetime](../ssh/multiplexing_keepalives_cleanup.md) and [book access/diagnosis](../ssh/book_access_diagnostics.md). These are full additional readings, not replacements for this unit's complete path derivations. All endpoints and identities are fictional placeholders.

**Login** creates an authenticated session under server account policy; it is not a grant to every filesystem, socket or API. A **private key** enables authentication signatures and must remain within its owner boundary. A **public key** can identify an allowed signer without supplying the signing capability. A **passphrase** protects a stored private-key representation; it is distinct from the remote account's password and does not prevent misuse of an already-unlocked agent. A **host key** authenticates the server to the client; a user's public key authenticates the user to the server. Reversing these roles breaks the trust argument. Acquire the intended host fingerprint/CA through an independently trusted route before accepting it.

An ordinary remote command passes through two shell contexts. The local shell builds ssh's argv. OpenSSH constructs a remote command string, whose spaces are not a general guarantee of original argv preservation. The server's configured shell interprets that string under its own environment. **PTY** means a pseudoterminal channel with terminal processing; `-T` declines it, while `-t` requests one. Exact byte tools normally require a reviewed non-PTY path. Stdin is a separate input stream; `-n` removes it, `-N` requests no remote command and neither means the same as `-T`. Parent/remote exit status, transport failure and exact output must be separated.

For most client scalar configuration values, first obtained wins: CLI before user before system, with more specific blocks before broad defaults. IdentityFile is a multiple-value exception. `ssh -G` prints evaluated configuration without performing a login, but evaluating arbitrary configuration can run Match exec or perform canonicalization-related lookups. The new config control therefore supports only named literal templates and refuses Include/Match-exec/canonicalization features. Hypothetical -G recipes select a known owned safe file and remain unexecuted.

**ProxyJump** provides transport through a jump host while the client still verifies/authenticates the final SSH endpoint. **Agent forwarding** delegates access to signing operations; a sufficiently privileged remote actor can use them without extracting the private key. A **ControlMaster** owns shared transport and a private control socket. Child sessions may reuse it with ControlMaster=no if ControlPath selects it. ControlPath=none disables sharing, which is why the applied book tunnel uses it. Persist/keepalive and an application deadline solve different lifetime problems.

## Worked cases

For compact tables, `C lo:51000` means C’s loopback address with port 51000, and `H lo:53000` means H’s loopback address with port 53000. Full external addresses identify the separate SSH transport. Each arrow is one connection’s endpoint pair, not a single packet crossing all three legs.

### E-01 — Browser to a remote development app with -L

H's app binds H 127.0.0.1:8000 and returns exact `REMOTE-DEV\n`. C's forward binds C 127.0.0.1:18000. Declare transport/target permissions and route success. The requester opens C loopback 51000→18000. The server side opens H loopback 53000→8000.

| Leg / owner | Request tuple | Reply tuple | Listener / connector |
| --- | --- | --- | --- |
|Requester on C |C lo:51000→C lo:18000 |C lo:18000→C lo:51000 |C ssh /C requester |
|SSH transport |C 192.0.2.10:52000→H 192.0.2.20:22 |H 192.0.2.20:22→C 192.0.2.10:52000 |H sshd /C ssh |
|Destination on H |H lo:53000→H lo:8000 |H lo:8000→H lo:53000 |H app /H server-side SSH |

The third source is H, not C's original browser source. Its body returns as channel bytes through the three established connections. Each leg needs its own valid transport/application behavior. Local-bind and target-bind localhost refer to different namespaces.

### E-02 — Fixed hostname target and resolver ownership

Replace -L's numeric target with app.lab.test: 8000. Declare H's isolated mapping to H 127.0.0.1; C lacks that application name. The forward can still work: H resolves the destination when opening the application leg. If the SSH server argument itself is a hostname, C separately resolves that transport host before connecting.

| Name | Lookup owner | Stage | Failure effect |
| --- | --- | --- | --- |
|SSH host H-name |C |Transport establishment |No SSH session if lookup fails |
|Fixed-L target app.lab.test |H |Later direct-tcpip target opening |Local forward can exist while target request fails |

Use two per-process mappings and a numeric SSH transport address in the future DNS-ownership experiment to isolate the target lookup. One global hosts file cannot demonstrate opposite resolver states faithfully.

### E-03 — -R moves the listener to H

C's app listens C 127.0.0.1:7000 and returns `CLIENT-APP\n`. C requests -R 127.0.0.1:17000:127.0.0.1:7000, with H policy enforcing loopback. H's requester connects H lo:54000→17000; C-side SSH opens C lo:55000→7000.

| Leg | Request tuple | Reply owner |
| --- | --- | --- |
|H requester→remote listener |H lo:54000→H lo:17000 |H sshd-side listener |
|Existing SSH transport |C 192.0.2.10:52000→H 192.0.2.20:22 |Transport still initiated by C |
|Client destination |C lo:55000→C lo:7000 |C app, connected by C ssh |

The application response begins in C and travels through the channel to H. If the fixed target is named client-app.lab.test, C resolves it. The server's PermitListen constrains H's requested listener; it does not give H a universal policy over arbitrary C-network target sockets.

### E-04 — GatewayPorts requested versus effective bind

Request -R 127.0.0.1:17000. Under the documented server template GatewayPorts=no, remote forwards are forced loopback. Under yes, wildcard is forced; the author's requested loopback string cannot prove effective loopback. Under clientspecified, the client may choose the binding subject to the reviewed configuration.

| Server template | Requested bind | Effective modeled exposure |
| --- | --- | --- |
|no |127.0.0.1 |H loopback |
|yes |127.0.0.1 |H wildcard |
|clientspecified |127.0.0.1 |H requested loopback |

Read daemon effective config and actual listener in the guest, then test which peer can reach it. Wildcard does not guarantee external reachability: routes/policy still matter. No global daemon edit is authorized. The future default is the narrow reviewed loopback fixture, not an exposed service.

### E-05 — Policy names are literal request fields

Declare H PermitOpen admits only a listed -L destination host/port pair. Do not assume app.lab.test, an alias and its current numeric address automatically match the same policy field. The documented PermitOpen matching does not resolve listed names to decide equivalence. Similarly an explicit remote listen 127.0.0.1 request differs from the name localhost for the documented PermitListen request matching.

The enforcement event is the forwarding request received by the daemon. A successful DNS lookup later does not retroactively authorize a rejected request. Freeze exact spelling/port/bind, effective policy and denial diagnostic in each case. Application-level authorization is still required after a permitted target connection; passing the daemon policy is not permission for every HTTP operation reachable there.

### E-06 — Setup failure and target failure

Case A: C's intended 18000 bind is occupied by an owned listener. With ExitOnForwardFailure=yes, the selected forward setup can fail; retain SSH status/diagnostic and actual listener ownership. Case B: bind succeeds, then H's target 8000 is down. Setup can be successful while a later requester channel fails to connect.

| Stage | Case A | Case B |
| --- | --- | --- |
|Forward listener setup |Fails/collides |Succeeds |
|Destination attempt |No valid new forward to use |Later target connection fails |
|Exact body |Unavailable |Unavailable |

ExitOnForwardFailure addresses requested setup failures, not every future destination error. A ready listener is not a health check for the ultimate app. Do not silently retry on an unrelated port and report the original contract passed.

### E-07 — -D proxy hostname versus local resolution

C listens SOCKS at 127.0.0.1:1080. H maps app.lab.test to H loopback; C deliberately does not. A domain-form SOCKS destination carries the name to the far-side connector H. In a selected local-resolution mode, the application tries C's resolver first and only supplies a numeric request if it succeeded.

| Application mode | SOCKS destination | Resolver | Prediction |
| --- | --- | --- | --- |
|Proxy hostname |app.lab.test: 8000 |H |Can reach declared H app |
|Local resolution |Numeric only after C lookup |C |Fails before useful target request under missing C mapping |
|Numeric request |127.0.0.1:8000 |No destination DNS |Targets H loopback in this forward |

The fixed curl comparison is --socks5-hostname versus --socks5 with explicit ambient-proxy exclusions. This OpenSSH study promises TCP CONNECT only; SOCKS protocol features such as UDP ASSOCIATE are not silently added. No claim of all-browser DNS privacy follows.

### E-08 — Allowed and denied target/response tests

Declare target H: 8000 permitted and owned target H:8001 denied by exact server policy, with both fixture apps ready. A request to 8001 must fail because of that policy, not because the app is absent. A separate 8000 request must complete handshake and return exact REMOTE-DEV bytes.

| Control | Needed evidence | Failure of interpretation |
| --- | --- | --- |
|Allowed 8000 |Listener/channel/target plus exact body |Wrong body cannot pass as transport success |
|Denied 8001 |Ready forbidden target plus effective deny and requester diagnostic |Missing target alone cannot prove policy denial |
|Response path |Leg tuples/owned app peer and accepted response |Tunnel setup alone cannot pass |

Use independent expected body bytes and record actual peer ports. A daemon policy counter/log may identify a denied request but does not establish a future allowed application's semantic result.

### E-09 — Tunnel lifecycle and inherited descriptors

Own the exact ssh child identity and descriptors, not a process name pattern. A supervised lifetime has setup, readiness, admission, request collection, stop-admission, child collection and cleanup stages. Closing one inherited descriptor/reference can leave another process retaining a socket. A daemon/transport crash can interrupt channel bytes mid-message.

For a framed request, partial output then EOF is a failed incomplete result. Keep its prefix and original failure; do not replace it with the next successful attempt. SIGKILL or guest crash may prevent shell cleanup, so the disposable VM has an external owned teardown path. Linux 016's process ownership and Linux 015's reference graph apply directly. SSH keepalive configuration is a selected implementation contract, not a hard end-to-end operation deadline.

### E-10 — Forwarded serving API and application authority

Declare an eventual model-serving app at H loopback 8443 reached by -L on local port 18443. The local listener belongs to C; server-side SSH connects to H; TLS reference identity remains app.lab.test under owned fixture trust. HTTP token/id/schema validation remains the app/requester's responsibility.

| Boundary | Authenticated/authorized subject | What it does not establish |
| --- | --- | --- |
|SSH transport |Host key and permitted user session |App certificate/name or inference truth |
|Forward policy |Specified listener/target request |Every reachable API operation |
|TLS |Intended app peer/chain |Correct model output/schema |
|Application |Declared caller/resource/result contract |General serving performance |

This is a prospective serving design linked to the roadmap and actual Transformer computation, not a delivered endpoint. Preserve every owner and three independent socket legs when debugging. A tunnel does not supply an automatically trusted client-source IP to the destination app.

For `-L`, a free local listener can be ready while `PermitOpen` denies the later destination channel. For `-R`, `PermitListen` can deny remote listener setup itself. `ExitOnForwardFailure` covers setup failure and does not certify the ultimate destination connection. The policy companion and hand oracles preserve these two different denied stages.

### E-11 — First login with host and user identity gates

Declare C connects to H192.0.2.20:2222, whose host fingerprint was obtained through a trusted fixture authority. C supplies a ready private signer whose public identity is authorized for user reader. The transport can authenticate H, then reader, then request the selected session. A matching host key with a locked unavailable signer still fails user authentication; a ready signer with a changed unverified host key must not bypass the server-identity gate.

| Gate | Positive fixture | Negative fixture |
| --- | --- | --- |
|Server identity |Matches trusted expected key |Unknown/changed key retained as refusal |
|User signing/authorization |Ready signer and allowed account |Public-only file with no signer, or denied account |
|Session |Requested shell/command under policy |Authentication alone grants no arbitrary operation |

The finite session model uses StrictHostKeyChecking=yes/BatchMode=yes premises and declared signer readiness. It validates no actual keys, secrets, certificates or account state. Record transport peer, trusted identity provenance, offered identity and requested operation before interpreting success.

### E-12 — Local argv boundaries can vanish remotely

Compare two hypothetical invocations under the stated ordinary shell grammar:

```text
ssh reader@HOST 'printf "%s" "two words"'
ssh reader@HOST printf '%s' 'two words'
```

First local argv has one remote-command element containing its quote characters. The remote shell receives `printf "%s" "two words"`, giving printf arguments `%s` and `two words`; output is two words with a space. Second local argv has separate `printf`, `%s`, `two words` elements; the joined remote text is `printf %s two words`, whose remote argv has two data operands. Reuse of `%s` yields `twowords`.

This worked comparison is a finite quoted-literal template, not an arbitrary shell parser. Never concatenate untrusted data into a remote shell fragment and claim local quoting proved remote safety. For complex structured input, define a reviewed remote program and bounded stdin protocol instead of inventing a universal quoting shortcut.

### E-13 — Variable expansion and stdin/PTY ownership

Set local TOKEN=LOCAL and remote TOKEN=REMOTE in a hand declaration. A locally double-quoted remote command can expand `$TOKEN` at C before transmission, even if quote marks inside that outer string look like remote quotes. Preserving a literal `$TOKEN` for the remote shell instead selects REMOTE under this fixture. The session control exposes only these named templates; it reads neither real environment.

Now a program expects a fixed stdin record. With `-n`, no such record is supplied; with `-T`, stdin can still be forwarded without a PTY. These flags are not interchangeable. A PTY can change newline/echo/signal and stderr behavior under its terminal settings, so exact binary/framed transfers use a separately specified no-PTY channel. A quiet `-N -T` forward is not a hung remote shell: no remote command was requested.

### E-14 — Protected key file versus signing agent

A stored encrypted private key is locked, and BatchMode excludes prompting in the model. A matching public file alone cannot sign. If a specifically selected ready agent owns that private identity, the client can request signing through it under the declared policy. The public file may help select that agent identity; it does not turn into a secret key.

Future fixture key generation, never run here:

```text
ssh-keygen -t ed25519 -f OWNED_IDENTITY -C course-fixture
```

`-t` chooses the algorithm, `-f` names an owned new file and `-C` adds a descriptive comment. Passphrase entry belongs to a secure interaction, not a command/log placeholder containing a real secret. Review existing-file conflicts and permissions before any future release. The private file, agent socket and server authorized-public-identity store have distinct owners and cleanup obligations.

### E-15 — Changed host identity is an incident, not a delete instruction

C's owned known-hosts record identifies H with key K1; the presented fixture changes to K2. Possible causes include an authorized rotation, different intended server or interception. Preserve K1, peer/alias/port and the failing attempt. Obtain authenticated rotation evidence and compare K2 through the trusted authority before updating only the owned record.

A hypothetical `ssh-keygen -F '[HOST]:2222' -f OWNED_KNOWN_HOSTS` searches that scoped identity: `-F` searches, brackets include the nondefault port and `-f` selects the file. `ssh-keyscan` can collect a presented key but cannot authenticate it. Blind deletion plus accept-anything would remove the required gate. HostAlias/IP/port interpretation and hashed records require selected-version/config evidence; the finite model refuses unknown/changed trust rather than verifying cryptography.

### E-16 — Configuration order and an accumulating exception

Known safe template has Host course (User reader, Port2222, IdentityFile course-key) followed by Host* (User generic, Port22, IdentityFile fallback-key). For destination course, User/Port come from the first matching specific block, while both identity entries accumulate. Reverse the blocks: generic User/Port win, even though the later block looks more specific. Supply CLI port 2200: it wins before either block.

| Source order | Effective User /Port | Identity list |
| --- | --- | --- |
|Specific then default |reader /2222 |course-key, fallback-key |
|Default then specific |generic /22 |fallback-key, course-key |
|CLI port 2200 then specific/default |reader /2200 |Same declared accumulated list |

Inspect the actual evaluated config of a known owned safe file before a future login. `ssh -G` is not a zero-effect sandbox for arbitrary config. Include/Match exec/canonicalization are refused by this control, not simulated incompletely.

### E-17 — ProxyJump authenticates two endpoints separately

C authenticates jump J192.0.2.30:2222; J opens a permitted TCP connection to final H10.20.0.2:22. The final SSH protocol endpoint is still C's client talking to H over that carrier. C checks H's host identity and final user authorization independently from J's. No forwarded agent is required when C owns the selected signers for both sessions.

| Connection layer | Packet/socket owner | Trust owner |
| --- | --- | --- |
|C→J SSH |C/J |C verifies J and authenticates jump user |
|J→H carrier TCP |J connector/H listener |Jump forwarding policy and routes |
|Final SSH carried stream |C/H SSH endpoints |C verifies H and authenticates final user |

J can deny/delay/misdirect the carrier, but a trusted final host check must not become “J was trusted, so accept any H.” Command-line destination options generally do not configure J; explicit reviewed per-host settings are needed. The proxy control scopes name lookup to a literal final target passed to J, with canonicalization excluded.

### E-18 — SFTP/scp versus remote shell transfer

Declare C uploads a literal `report.txt` to H's owned directory. Current upstream scp uses SFTP; sftp also requests that subsystem. If it is unavailable, authenticated SSH alone cannot supply the transfer. A legacy scp `-O` case instead uses its remote-shell protocol and has separate quoting/glob behavior. Do not generalize legacy remote wildcard handling to the current SFTP default.

`scp -P 2222` chooses a connection port, while lowercase `-p` requests metadata preservation; neither validates content. The transfer model assumes host/account trust separately, then records sender/receiver, subsystem or remote command, declared path and independently matching/mismatching content. A successful status with the wrong content fails the file predicate. It does not read the filesystem or perform checksums against real files.

### E-19 — rsync directory naming and dry-run limits

Declare C source directory src contains a.txt, and H destination dest already exists as a directory. `src/` means copy contents, proposing dest/a.txt; `src` means include the directory name, proposing dest/src/a.txt. This stated destination premise avoids ambiguity about creation/renaming. With a remote-shell transport, rsync processes act as sender/receiver over SSH; `host::module` would instead name a different daemon design excluded here.

A future `rsync -an -e 'ssh -p 2222' src/ reader@HOST:dest/` is hypothetical: `-a` selects its archive bundle, `-n` requests a dry run, `-e` selects the remote shell and its port, and the final two operands name source/destination. Dry-run proposals are not observed transferred bytes, atomic publication or a full backup. Destructive delete options are not part of this teaching control.

### E-20 — Multiplex child exit does not necessarily close transport

Declare one ready privately owned master for reader@H:2222 and two attached child sessions. Closing child1 leaves child2 and the master. If persistence is enabled, closing the last child can leave the master idle for its configured reuse interval. A new child can reuse the same authenticated transport; it is not evidence of a fresh host/user authentication handshake.

| Event | Session count | Transport claim |
| --- | ---: | --- |
|Two children attached |2 |One retained master |
|One child finishes |1 |Other child/master remain |
|Last child finishes with Persist 60 |0 |Idle master can remain |
|Owned master exit request |Declared termination action |Actual child/transport collection still needs readback |

ControlPath is a local authority endpoint, so protect its directory and distinguish host/user/port identities. ControlMaster=no alone does not prevent reuse. For a deliberately standalone tunnel select ControlPath=none and own that process separately.

### E-21 — Book access is a three-leg practical path

The actual book-opening guide (not included in public edition) is a dated input, preserved unchanged. Replace its personal login/path with fictional READER/HOST/BOOK_ROOT in this teaching recipe. The book computer B runs its owned loopback server on8765; C's browser is on the other computer.

```text
ssh -N -T -o ControlPath=none -o ExitOnForwardFailure=yes -L 127.0.0.1:8765:127.0.0.1:8765 READER@HOST
```

`-N` requests no command; `-T` no PTY; `ControlPath=none` disables connection sharing; ExitOnForwardFailure covers setup; `-L` binds C loopback8765 and asks B to connect to **B** loopback8765. C's browser URL is http://127.0.0.1:8765/textbook/index.html. If C8765 is occupied, use local 8766 while B stays8765, then change only the browser port. A ready tunnel still fails if B's server is down or body/resource is wrong. Browser notes remain in the browser creating them; they do not migrate through the tunnel. Stop only the owned tunnel/server started for this reading session, leaving unrelated instances untouched.

### E-22 — Keepalive, command status and layered diagnostics

Declare ServerAliveInterval15/CountMax3: an unresponsive transport can be detected on an approximate45-second probe scale. This is not a total operation deadline: a responsive transport can carry a slow command indefinitely under other limits. ConnectTimeout concerns connection/initial exchange; stdin/output/framing, command execution and cleanup need the supervisor's separate deadline contract.

For fixed remote exit7, ssh can report the remote status; transport error255 is another source. The bare number255 can be ambiguous if an actual remote program also returns255, so retain stage/diagnostic/output instead of decoding every status as one cause. Hypothetical `-vvv` diagnostics identify config, identities and connection/channel stages but can expose metadata; capture bounded/redacted evidence. A requester HTTP timeout after a ready forward is not an SSH login failure. Preserve first failures and unavailable observations, then retest exact allowed response plus ready forbidden control after any narrowly authorized repair.


## Exercises and complete solutions

**P1:** identify the two -L loopback owners. **Solution:** listen 127.0.0.1:18000 belongs to C; target 127.0.0.1:8000 belongs to H. H opens the application socket; original requester headers are not NATed into it.

**P2:** who resolves a fixed -R name? **Solution:** C opens/resolves the fixed destination, while H owns the remote listener. C still initiated the SSH transport.

**D1:** requested -R loopback but GatewayPorts=yes; report says private bind. **Solution:** the effective modeled bind is wildcard under that server setting. Read effective config/listener; requested text alone is insufficient. Correct only the owned fixture policy if narrow exposure is the contract.

**D2:** ExitOnForwardFailure did not catch target-down. **Solution:** it concerns setup; the later target connection is separate. Retain channel/target diagnostic and require exact body, without confusing a ready forward with a healthy app.

**G1:** test -D DNS ownership. **Solution:** numeric SSH host, H-only target mapping, C-missing target mapping, fixed domain-mode versus local-mode request and explicit proxy settings. Record name value carried to SOCKS, resolver owner and target leg/body. Browser-specific DNS behavior remains a later independent case.

**G2:** write authority/cleanup requirements. **Solution:** owned offline guest/accounts/keys/known-hosts/config, high ports, narrow forwards/targets, actual daemon readback, retained child identities/captures/readiness, fixed bounded requests and exact responses. Stop admission on first failure, collect owned children/resources and preserve cleanup failures. No ambient credentials, global sshd edit or broad process kill.

## Additional practical SSH exercises and complete solutions

**P3:** CLI port 2200; wildcard Port22 before specific Port2222: port? **Solution:**2200, obtained before file values. Without the CLI override,22 wins in that order. IdentityFile can still accumulate; no login or actual file state follows from this calculation.

**P4:** Ready -L listener, PermitOpen denies the ultimate host: setup failure? **Solution:**not necessarily. The free local listener can be ready while the later destination channel is denied. ExitOnForwardFailure is not an application permission/health oracle; preserve separate setup/channel/body fields.

**P5:** Local8766 forwards to B8765; which browser URL and target owner? **Solution:**C uses http://127.0.0.1:8766/textbook/index.html; destination connector on B uses B127.0.0.1:8765. C and B loopbacks are different contexts. Do not change the remote server merely because the local port changed.

**D3:** A remote command passed as separate local argv loses a space in one data value. **Solution:**local shell argument boundaries were joined into remote command text and reparsed. Compare actual intended local argv, transmitted text and the fixed remote grammar. Choose a reviewed complete command string or structured stdin protocol; never call one local quote sufficient for arbitrary untrusted remote text.

**D4:** ControlMaster=no is reported to guarantee a new transport. **Solution:**it can still attach to an existing master selected by ControlPath. In the standalone book contract use ControlPath=none; in a multiplex design inspect exact socket/owner and account for retained transport/session references.

**G3:** Design a host-key rotation record. **Solution:**retain old key/peer/alias/port/failure, independently authenticated rotation authority and expected new identity, narrow owned known-host update, positive final host verification and wrong-key negative. Key collection alone proves no identity; do not discard the old failing evidence.

**G4:** Design an agent delegation boundary. **Solution:**identify owner/signing identities, socket access, constraints/lifetime/confirmation and trust of every delegated host. A remote privileged actor may use signing capability; no claim that unrevealed key bytes prevent all misuse. Prefer a declared local-signing ProxyJump design where appropriate and keep application/account authorization separate.

**G5:** Design exact transfer/lifecycle acceptance. **Solution:**specify sender/receiver/path/protocol/host trust, ready allowed and forbidden destination, independent content/metadata predicates and limits, plus process/control-socket ownership and collection. A dry run is a proposed change list. A child exit may leave a master; an SSH status may leave remote completion uncertain. Preserve original failure and secondary cleanup errors.


## Checkpoint and source boundary

Draw -L/-R/-D with listener/connector/resolver and return bytes, then name one daemon-policy gate and one application gate. The trusted computing base (TCB), the components whose correct behavior the argument depends on, includes SSH clients/daemon/keys/config/kernel/app and supervisor; authentication is not total confinement. Controls ssh-owner and ssh-policy follow the full worked cases. Carried S14–S19 (not included in public edition) and dated new-source rechecks supply interfaces, not local observed behavior.
