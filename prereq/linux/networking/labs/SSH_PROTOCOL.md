# Isolated SSH forwarding lab — specification, not an executed lab

Date: 2026-10-05. Requires a later Root source/execution release. No server, socket, key, VM, namespace, browser or runtime is created by this packet. The setup sequence below is a proposed contract for future reviewed code. Environment-dependent commands are recipes and have no fabricated output blocks.

## Learning purpose and boundaries

Demonstrate exactly which side listens, which side opens the destination, which resolver owns a hostname request and how response bytes return for -L/-R/-D. Demonstrate that authenticated SSH setup is not destination/application success. This is a fixed TCP CONNECT study, not a production remote-access deployment, UDP proxy, IP VPN or malicious-code sandbox.

Use a provisioned **disposable Linux VM containing the entire lab** with a console retained by the lab owner. Its virtual adapter is disconnected, no bridged/NAT/host-only uplink is attached, and no shared folder contains personal credentials. Inside that guest only, create Client C, SSHHost H and Observer O network namespaces on one owned veth/bridge test link. Run the browser-equivalent CLI requester inside C; a later genuine browser example requires a separately reviewed way to execute the browser in C or a guest desktop. Do not attach this topology to the everyday host to make a browser reachable.

Namespace isolation scopes networking, not filesystem/process authority. Guest-root provisioner and guest kernel are trusted. SSH daemon privilege separation, test account, generated keys, fixture application, resolver configuration, capture tools and evidence writer are part of the trusted implementation. No real user/home account or authorized_keys is read or modified. Namespace names and all child processes belong to this one guest run; host firewall/sshd/router and personal browser proxy remain untouched.

## Topology and finite interface

| Owner | Interface/address | Fixed listeners / fixture identity |
| --- | --- | --- |
| C | test eth0 192.0.2.10/24, lo up | AppC on127.0.0.1:7000 returns `CLIENT-APP\n`; -L on127.0.0.1:18000; -D on127.0.0.1:1080 |
| H | test eth0 192.0.2.20/24, lo up | Lab sshd on192.0.2.20:2222; AppH on127.0.0.1:8000 returns `REMOTE-DEV\n`; -R on127.0.0.1:17000 |
| O | test eth0 192.0.2.30/24, lo up | Owned observer requests; no default route outside the lab |
| Switching namespace | Three owned veth peers and lab bridge | L2 only; no uplink and no IP-forwarding/NAT dependency |

H's private lab name mapping maps `app.lab.test` to127.0.0.1. C has no corresponding mapping. Place owned hosts/resolver files in the guest run directory and mount them only into the declared fixture process contexts using a reviewed mount-namespace mechanism. A network namespace alone does not create independent /etc/hosts or resolver configuration. If this mapping cannot be made independent, the DNS-owner cases are unavailable and cannot be replaced by an unverified ambient resolver. Every fixed fixture uses numeric SSH server192.0.2.20 to avoid confusing server-name lookup with target-name lookup.

Each requester performs one bounded request with an explicit nonce/path and expects an exact status/body. Fixture services must validate request syntax, emit a deterministic response body and expose a readiness/exit-status channel owned by the supervisor. Record actual allocated ephemeral ports. Ports above1024 avoid privileged-bind dependency, but do not eliminate daemon provisioning or namespace/capture privileges.

## Capability and setup gate

Before execution release, specify/pin guest image, kernel, OpenSSH client/server, iproute2, curl, nftables if used for isolation and tcpdump. Provisioner needs sufficient guest authority for network namespace/veth/bridge construction and mount isolation: CAP_NET_ADMIN in the owning network contexts and CAP_SYS_ADMIN for the chosen named-namespace/mount setup; capture may require CAP_NET_RAW and tool-dependent CAP_NET_ADMIN. Daemon setup may need guest root for its declared privilege-separation/user transition. App/requester/SSH-client processes should run as the dedicated guest test account with no admin/raw authority. Namespaces behind restricted user namespaces are not an automatic substitute; source and effective permissions need separate review.

Future preflight establishes:

1. Guest identity is the allocated disposable image, with retained console and no external adapter. Capture its boot/config provenance. Refuse an everyday-host or ambiguous target.
2. All proposed resource names are absent. Use a run-specific prefix and retain ownership as each namespace, link, file and process is acquired. Linux interface names remain within IFNAMSIZ limits. Collision means stop, not deleting a pre-existing matching name.
3. Required binaries/options/kernel facilities exist. Read back network/mount namespace identities and capability sets for provisioner and workers. A denied operation is recorded as unavailable, not silently escalated on the host.
4. A guest-only directory with mode0700 owns config, keys, logs and fixtures. No shell-source construction from paths: fixed argv with quoted arguments. Keys are generated solely for this lab, never copied from HOME or an agent. Evidence records public identity fingerprints, not private key material.
5. Provision one disposable guest account and a standalone sshd config in that directory. Generate a lab host key and a client key; provision the public authorized key only for that account. Use a separately owned known_hosts file from the provisioning trust channel; strict host-key checking stays on. No trust-on-first-use acceptance from an unverified network exchange.

## Declared daemon/client policy

Baseline standalone daemon listens only H192.0.2.20:2222; uses the lab key/account/authorized-key file; disables password/keyboard-interactive, agent/X11/tunnel forwarding and unwanted user environment/rc behavior; permits only the selected lab TCP forwards. Keep -N/-T sessions as owned foreground child handles; do not rely on a background login shell. The implementation must verify exact version-supported settings with syntax checking and effective configuration read-back before launch.

Baseline allowlist: local/dynamic destinations127.0.0.1:8000 and exact name app.lab.test:8000; remote listen127.0.0.1:17000; GatewayPorts=no. `PermitOpen` compares its allowed destination strings, so explicitly list the names used rather than assuming the server's resolution of app.lab.test automatically equates it to127.0.0.1. `PermitListen` distinguishes explicit127.0.0.1 from a request named localhost. The complete selected version's daemon policy and authorized-key restrictions must be reconciled; quoting a request is not authorization.

This policy restricts protocol forwarding requests, not every relay an account might create if separately given shell execution authority. A future hardened no-session forwarding account needs its own reviewed account/session restrictions; do not claim this finite lab establishes general confinement. A remote -R destination is client-side policy; PermitListen alone cannot authorize or constrain all endpoints in C.

Client recipes use only the generated identity, explicit strict-known-hosts policy, clean configuration, no agent forwarding, no multiplex master and no personal config. Example **in C, after setup and policy verification**:

```text
ssh -F none -N -T -p 2222 -i LAB_CLIENT_KEY -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile=LAB_KNOWN_HOSTS -o ExitOnForwardFailure=yes -L 127.0.0.1:18000:127.0.0.1:8000 lab-user@192.0.2.20
```

`LAB_CLIENT_KEY`/`LAB_KNOWN_HOSTS` are placeholders for newly owned guest files, not environment variables, user credentials or instructions to execute now. The frozen implementation must pass real absolute paths as individual argv elements and set a private working/environment contract. Verify -F none support on the selected build; no fallback to ambient configuration. -R and -D experiments use new isolated tunnel children and respective options, with known listener/target ownership. Do not reuse stale connections across changed-policy tests.

## Proposed ordered setup and observation

1. Capture baseline owned guest state and capability gate; create the run directory, namespace/mount contexts, bridge and veths without uplinks. Bring lo and declared links up; assign numeric addresses; verify namespace ownership and routes. No guest default routes are required for the single lab link.
2. Apply per-process H mapping and C absent-mapping contracts. Verify relevant resolvers with their own process configuration. Start AppC/AppH as dedicated unprivileged children; wait for explicit readiness and inspect bound endpoints in the correct contexts.
3. Check and start standalone H sshd with captured diagnostics/child handle; readiness requires listener plus a verified authenticated fixed test, not a sleep. A socket test alone does not prove host-key/user policy.
4. Start bounded captures in C/H/O on the owned interfaces/lo as needed; record capture process handles and readiness. Limit size/duration, store only lab traffic and evidence. Explain encrypted SSH transport versus separately visible loopback application legs.
5. Execute each case below under new run/case identifiers. Save exact request, stdout/stderr/status, socket state, target application observations, tunnel diagnostics and packet tuple relation. Treat nondeterministic error text/ports as captured evidence with typed expected predicates, not fabricated fixed strings.
6. Restore only changed per-case owned service/policy state and verify it before the next case. A failed case preserves its evidence. Exhausting a deadline begins declared abort/cleanup; it is not a hard scheduling guarantee.

## Frozen case inventory proposed for later review

| Case | Deliberate state/request | Expected predicate, not actual output |
| --- | --- | --- |
| SSH-01 Local positive | C requests -L18000→H loopback8000; C request to local forward | Exact REMOTE-DEV response; listener in C; destination socket in H; SSH transport H2222; three connection pairs accounted for |
| SSH-02 Remote positive | -R H loopback17000→C loopback7000; H requester connects | Exact CLIENT-APP response; listener in H; target connection in C; return bytes captured/observed |
| SSH-03 Dynamic numeric positive | -D C1080; numeric SOCKS CONNECT to127.0.0.1:8000 | H AppH response, no target-name lookup required; explicit TCP CONNECT scope |
| SSH-04 Dynamic hostname positive | curl --socks5-hostname with app.lab.test | H-side mapping used; exact response; request includes hostname |
| SSH-05 Local DNS negative | curl --socks5 with the same unresolved name in C | Explicit local lookup failure; no successful destination leg; no accepted response |
| SSH-06 Exposure negative | O connects to C192.0.2.10:18000 while -L is loopback-only | No successful application response; actual bind/capture explains nonacceptance; no claim that every failure must be identical ECONNREFUSED text |
| SSH-07 Remote exposure negative | O connects to H192.0.2.20:17000 under GatewayPorts=no | Same nonexposure requirement and effective H listener read-back |
| SSH-08 Target down | Stop only owned AppH; tunnel listener remains ready; send a request | Application failure, target-side refusal/error evidence; ExitOnForwardFailure does not retroactively attest target success |
| SSH-09 Forbidden target | Request local/dynamic target H127.0.0.1:8001 outside allowlist | Policy-denied channel; no connection to forbidden target; listener setup alone may still succeed |
| SSH-10 Forbidden remote listen | Request H127.0.0.1:17001 outside PermitListen | Setup request denied, no accepted listener at17001; -R setup failure observed |
| SSH-11 Owned local bind collision | Start a fixed owned dummy listener on C18000, then attempt new -L | Forward setup fails, original dummy remains owned and responsive; no killing arbitrary listener |
| SSH-12 Tunnel lifecycle | Close the one owned tunnel child and collect its status, then issue fresh request | Owned forwarding listener disappears; new request fails; AppH remains separately alive; no assertion that existing requests completed correctly |
| SSH-13 Policy changed only in isolated daemon | New daemon config denies TCP forwarding; use fresh tunnel | Denied forwarding rather than a “successful” direct bypass; capture server policy/source version |
| SSH-14 Host identity negative | Client uses an owned mismatched known-hosts fixture | Authentication path rejected before accepted forwarding; strict checking retained; original key fixtures preserved |

Optional reviewed extension: GatewayPorts=clientspecified and one explicit H test-link bind, with O allowed request and exact response, plus O denied destination cases. This is not required to expose any real interface. GatewayPorts=yes wildcard behavior can be taught from the hand source and a separately released isolated fixture. TLS-over-forwarding is a later explicit local-CA/identity fixture, not claimed by the HTTP-only initial study.

## Evidence schema and failure response

Before run, freeze expected case IDs, fixed response bytes, authority/topology, request time bounds, capture contracts and actual executable source hashes. Per case retain `expected`, `actual`, `availability`, `passed`, request/response tuples and observation locations, effective listener/daemon policy, stdout/stderr/status and tunnel/app child statuses. The `actual` field is absent or null before execution; it cannot contain these expected predictions. Report unauthenticated setup, policy denial, target connection failure, application mismatch, timeout and cleanup failure separately. Raw logs/captures stay linked rather than flattened into a success counter.

Allowed tests require exact application responses and the identified reverse path. Denied tests require the specific denial/nonexposure mechanism plus capture/socket/policy evidence; “no output for one second” is insufficient. Capture unavailability may block packet-level acceptance even if a CLI response works. Supervisor failures stop new admission and retain the first failure plus secondary cleanup failures.

## Owned cleanup and residual checks

Immediately retain child identity handles, namespace handles/names, bridge/veth identities and owned files when acquired. On completion/failure, stop admission; request cancellation of only registered requesters/tunnels/captures/apps/sshd; allow declared grace; signal through owned identities; collect every direct child and any explicitly managed adopted descendant. Group signaling needs a source-reviewed membership/ownership design; matching process command text is not ownership. Cleanup after supervisor SIGKILL or guest failure remains outside a trap guarantee; destroying the whole disposable guest is the final external recovery policy.

Close owned descriptors and namespace references; undo only the private per-process mounts; remove only registered veth/bridge resources and named namespaces, after associated processes exit. Namespace-name deletion alone is not proof of release. Preserve logs/captures and public identity fingerprints for review; remove only owned ephemeral private key files according to the reviewed retention policy, never print them. Verify no owned listeners/processes/names/links/mounts remain, retain cleanup errors and keep the offline guest boundary. No host flush ruleset, killall, recursive guessed-path deletion, personal config restoration or router action is permitted.

## Acceptance and remaining work

This document is a specification only. It still needs complete fixture code/API teaching, exact selected version/config review, independent expected-oracle review, capability/topology release, actual execution/failed-attempt evidence, independent native/report acceptance and desktop reading/control/navigation acceptance. See [OpenSSH interfaces](https://man.openbsd.org/ssh.1), [server policy](https://man.openbsd.org/sshd_config.5), [client failure semantics](https://man.openbsd.org/ssh_config.5), [curl SOCKS behavior](https://curl.se/docs/manpage.html) and [namespace lifecycle](https://man7.org/linux/man-pages/man8/ip-netns.8.html).

## Development recipe and intended driver mapping

The historical approved planning body is preserved byte-for-byte in history/APPROVED_SSH_PROTOCOL.md.txt. In this prospective development copy only the recipe fence tags change from console to text, so a global Markdown example scanner cannot mistake an unreleased guest recipe for actual execution. After separate source and guest release, Central may allocate the intended laboratory Markdown path. Any future operational driver will be authored as .py.txt with an explicit intended .py mapping, full API teaching, fresh attempt ownership and frozen source/input hashes before execution. No operational driver, host/guest setup or lab result is supplied by these recipe texts.
