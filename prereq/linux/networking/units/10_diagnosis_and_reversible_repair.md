# NET-J — Diagnosis, reversible repair and evidence

Source02 expanded candidate (2026-10-06; full Source01 prose retained). Prerequisites: NET-A through NET-I, [Bash failure design](../../lessons/01_bash/006_robust_scripts_and_failure_design.md), descriptor/process ownership and the two future isolated lab protocols. This casebook performs no diagnostics against the host and supplies no measured serving incident.

## Goals and method

A **symptom** is an observed condition at a named point, such as a requester timeout. A **hypothesis** explains it under stated assumptions. A **discriminating observation** separates competing explanations. A **repair** changes demonstrated faulty owned state. A **retest** checks the original acceptance predicate plus relevant denied controls. An **incident record** retains what happened, including failed attempts and unavailable evidence. The **trusted computing base (TCB)** includes the sources of observations, their identity/configuration, parsers, supervisor and relevant kernel/application mechanisms; trusted input still needs a truthful interpretation.

Use the loop: preserve original request/context→list competing hypotheses→choose narrow observations in both directions→localize a mechanism→propose/apply only an authorized owned repair→retest layers/response/denial→collect cleanup/evidence. A timeout alone is compatible with name resolution, route/neighbor, policy, reply loss, incomplete handshake, framing, delayed application and local resource failure. “No packet in file” can also mean the capture failed or observed the wrong interface. Define observation readiness/scope and exit status before treating absence as evidence.

## Tool interfaces before recipes

`ip address` describes interface/address state; `ip route get` performs a lookup at specified destination/source/interface/context; `ip rule` describes table-selection policy; `ip neigh` describes local next-hop state. `ss` describes inspected sockets/states; process details may be unavailable under permissions. A resolver/DNS tool inspects its particular lookup path, not automatically every application's hosts/NSS/proxy cache. `curl` exercises a selected URL/proxy/TLS/body path; status alone is not the exact-result oracle. Bounded `tcpdump` observes named interfaces/filter scopes; `nft` counters/rules and conntrack tuples need correct namespace/hooks/flow identities.

Observation recipes require a future released guest topology and actual tool support:

```text
ip -n OWNED_S route get 198.51.100.2
ip -n OWNED_S rule show
ip -n OWNED_S route show table all
ip netns exec OWNED_S ss -lnt
ip netns exec OWNED_S sysctl net.ipv4.conf.all.rp_filter net.ipv4.conf.s0.rp_filter
ip netns exec OWNED_R nft list ruleset
```

Names/interface are registered placeholders; output/status is unavailable here. No recipe changes everyday-host state. Captures must bound bytes/time, redact credentials and collect helpers. Privilege denial is an unavailable observation, not absence of a target.

## Translation practice

“Refused means firewall”: absence of a listener or an active reject/reset can both cause refusal; inspect socket and path evidence. “Timed out means port closed”: silence is ambiguous. “Health endpoint passed, so inference works”: a different resource/path/backend/load may fail. “Rollback command exists, so recovery guaranteed”: console/owner/atomicity and actual restoration checks must be specified, with crash recovery separate.

## Evidence sets, unavailable fields and reversible plans

An **evidence set** is a list of observations with scope, readiness, status and source identity. A missing observation and an observed absence are different values. The new diagnosis control begins with several competing hypotheses and removes only those contradicted by selected successful fixed evidence. Unavailable capture/readback does not remove hypotheses. It reports a surviving set and a discriminating next observation, not universal diagnosis from a timeout.

A **reversible plan** records candidate/current owned state, authority, narrow change, first-error stop, effective readback, allowed/denied/response retest and rollback verification. Reversion intent is not recovery evidence. An old flow/pooled connection can retain state across a ruleset/DNS/config change; choose fresh identity when testing current selection, while preserving existing-flow observations. Raw helper exit status and unavailable predicates stay in the record even if another path later succeeds.

## Worked incident casebooks

### J-01 — Immediate refusal with wrong bind

Declared A targets B 192.0.2.20:8000; B's app listens only 127.0.0.1:8000. Competing hypotheses: no matching listener versus explicit reject policy. Inspect B's namespace/family/bind and request/reply capture plus reject counter under released scope. If the only listener is loopback and policy does not account for the refusal, socket mismatch explains the fixed case.

Repair the exact owned app bind/target design, not the global firewall. Retest intended external request with exact body and a deliberately forbidden path. Do not broaden wildcard exposure without specifying caller authorization. Socket setup, transport handshake and body remain separate result fields.

### J-02 — Timeout before a neighbor resolves

A has a valid off-link route via R but the declared neighbor response is absent. Competing hypotheses: wrong route, ARP/NDP failure, downstream drop or reply loss. Observe route selection with the original source/context, local neighbor state, neighbor request at A link and IP ingress at R. Fixed failure shows gateway-directed neighbor request but no completed neighbor/path to R.

Repair only the owned link/address/neighbor fixture defect after its evidence identifies it. Retest neighbor exchange and complete service response; verify forbidden service remains denied. A route-get success alone cannot clear this incident, and capture permission denial invalidates the “not at R” predicate.

### J-03 — RN-04 external missing return route

C→E:9000 through R appears as SYN bytes at E link. Competing hypotheses: endpoint source-validation discard, socket/policy mismatch, absent reply route. In this fixed control, verify E all/actual e0 rp_filter 0 and effective maximum 0, ready listener/allowed policy, rules/all tables and absent route to original C before **each** RN-04/RN-05 phase. No alternate/default/policy return route may silently exist.

Prediction under those predicates: socket matching is expected but not proven by capture alone; SYN-ACK cannot return, so no complete handshake or accepted HTTP request/body. Paired scoped SNAT source R 198.51.100.1 uses E's connected return route, retaining absent original C route. RN-05 must actually complete handshake and exact `EXTERNAL\n` under later release, with changed peer/tuple and inverse destination recorded. No timeout-only pass.

### J-04 — DNAT correct, wrong INPUT permission

E contacts R:8080; mapping selects S:8000. Competing hypotheses: wrong transform, no backend listener, wrong filter hook or missing return route. Inspect before/after tuples, selected backend route, ready S listener, FORWARD/INPUT counters and S's own reply state. In this fixed failure only INPUT was allowed, while FORWARD drops the translated flow.

Repair the owned forwarding permit for the exact translated tuple; retain local R policy separately. Retest BACKEND body and unrelated published/local denied controls. Adding a broader INPUT allow or a second arbitrary reverse-DNAT rule does not establish the missing forwarding permission.

### J-05 — RN-09 backend missing return route

S receives translated SYN at its link but no completed handshake. Verify S all/actual s0 rp_filter 0/effective maximum 0 and absent route to E/rules/all tables before every RN-09/RN-10 phase, with allowed listener/policy. This removes pre-TCP source-validation as the fixed failure and identifies missing SYN-ACK return. Do not report an HTTP handler accepted the request.

The paired RN-10 applies scoped source R 10.20.0.1 and verifies S's connected return path while original E route remains absent. Predict complete handshake and exact `BACKEND\n`; future evidence must include original/translated/reply tuples and source-identity change. Preserve R forwarding-enable-before-final-settings order and all readbacks. No host sysctl change follows from the control.

### J-06 — SSH forward ready, target lookup fails

C's-L listener 18000 is ready, but requests fail. Competing hypotheses: SSH transport/channel policy, H destination lookup, H listener or application body. Inspect effective forward policy and owned transport diagnostic, then H's resolver context/selected target and listener. C-only name success does not prove H resolves the fixed -L target.

Repair the owned H mapping or exact target under its contract, not ExitOnForwardFailure or an unrelated host resolver. Retest exact REMOTE-DEV bytes plus forbidden target denial. A complete SSH login and local bind are setup evidence; the destination connection/body need their own fields.

### J-07 — TLS mismatch after a correct tunnel

Transport legs work but requester URL uses 127.0.0.1 while certificate identifies app.lab.test. Competing hypotheses: wrong service identity, untrusted issuer, wrong target/app. Inspect intended reference identity/SNI, presented fixture certificate/trust policy and HTTP authority/resource, with no secret/private key logging.

Repair the owned fixture name/certificate/socket-routing relationship while retaining verification. Retest a valid identity/chain/body and wrong-name/untrusted-issuer negatives. Disabling checking would remove the required security gate rather than fix it. SSH host authentication is separate from app TLS identity.

### J-08 — Handshake works, large output stalls

Competing hypotheses: PMTU/error-path failure, app framing, receiver backpressure, inference work delay. Record size/DF/PTB/retransmission boundaries and application request/read/write timing in a fixed later guest. Small handshake success establishes only a small transport path. If a declared bottleneck and blocked required size feedback are independently supported, make the owned MTU/error-policy correction; otherwise leave the competing causes open.

Retest the complete bounded response and denied path, not just a ping. A100Mbit/s hand BDP derivation is not a serving benchmark and cannot prove repair improved production latency. Preserve unknown remote completion if the requester times out.

### J-09 — DHCP/DNS control-plane ownership

A guest's intended address/gateway/DNS differs from effective leased settings. Competing hypotheses: stale lease/configuration, wrong link/authority, application resolver cache or route/policy error. DHCP is an address/configuration control-plane protocol; it does not grant universal application authorization. Freeze the selected lease/client/server context before a later DHCP exercise; no DHCP server exists in this packet.

Observe effective address/routes/resolver owner and lease provenance safely, then compare the application's selected peer. DNS zone administration also needs explicit authoritative ownership/serial/change/recovery design; editing a local hosts file is not a global zone change. Repair only owned state and retest actual application resolution/path/body. Wider DHCP/DNS administration labs remain roadmap obligations, even though this case teaches diagnosis.

### J-10 — Load-balancer health and reversible deployment

Declare a future frontend reports health 200 while one inference resource/backend returns malformed result. Competing hypotheses: health endpoint too shallow, wrong backend selection, persistent binding/pool state or resource-specific app failure. Correlate frontend/backend request IDs, selected actual peer, body/schema and routing/TLS path. A health probe cannot establish every backend or task result.

For the future owned policy change, prepare the full reviewed candidate, syntax-check in the guest, apply atomically and read effective state through retained console. Keep original owned state/restore protocol and fresh-flow versus old-state distinction. Stop admission on first failure and preserve attempted change, partial observations and cleanup errors. No unscoped flush or everyday-router repair is authorized. Canonical publication and production deployment are separate permissions from source authorship.

### J-11 — A timeout with successful link evidence

Requester times out. Candidate hypotheses are route/neighbor, forward policy, endpoint source validation/return, listener and application framing/work. Valid endpoint capture shows the fixed SYN at S's link; this rules out “request never reached that link” under its scope, but not source-validation discard before TCP. Readback successfully proves all/actual-ingress/max 0 and ready allowed listener, plus absent original-source route: now fixed missing SYN-ACK return is the supported cause, with no ordinary handshake or accepted HTTP.

If that readback was unavailable, keep source-validation and return explanations open. A screenshot of a SYN row in a declared browser table is not the successful capture named here. Paired scoped SNAT response, exact body and tuples can corroborate the fixed return mechanism only under separately released native evidence.

### J-12 — Login succeeds but book HTTP fails

C's SSH tunnel setup is ready with own ControlPath=none transport; B's loopback8765 server is absent. BrowserC8765 can reach the local listener but the B-side target connect fails. Competing causes include PermitOpen denial, target down, wrong target context, proxy/browser scheme or app resource/body. Inspect transport/channel diagnostic, exact B listener and URL path/scheme; do not edit the router.

If local 8765 was occupied, the tunnel never obtained its declared listener, a different earlier failure. Alternate C8766 still targets B8765 and changes the browser URL accordingly. A reused master could confuse lifetime/readiness, which the standalone recipe excludes. Repair only the demonstrated owned fixture state, then require full book resource plus a denied control. Browser notes are local storage, not remote server files returned through SSH.

### J-13 — Effective configuration differs from displayed intention

Source config places broad Port22 before specific Port2222. A user reads the latter and diagnoses a network drop at 2222, but the safe evaluated template selects22. Preserve exact CLI/config order, intended alias and actual selected peer before packet probes. For arbitrary files, ssh-G can evaluate effectful directives; do not run it as a universal safe parser. This source's finite config calculation uses only its reviewed literal templates.

With multiplex reuse, even changed config may not cause a fresh transport handshake. Record master/control socket/owner and child relationship before claiming a new key or peer was used. A successful transfer through a retained master does not close a separate new-login host-trust failure. Preserve both attempts and plan fresh-versus-existing tests explicitly rather than deleting a control socket by guess.

### J-14 — Scoped repair, partial failure and truthful rollback

Declare an offline guest candidate changes only an owned FORWARD permit. Syntax is accepted, application test fails wrong body and cleanup capture collection also fails. First-error record remains wrong body; append cleanup failure instead of replacing it with syntax success. Retain exact before/candidate/effective state, rules/tuple/request identity and partial response.

A rollback transaction restores owned rule bytes, then effective readback and original allowed/denied/body predicates must be retested under a reviewed recovery plan. Restoring text alone does not restore expired/retained connection state or prove availability. Console/VM teardown authority is prepared separately; no broad flush or unrelated host repair is permitted. Canonical publication requires its own real source/behavior/saved evidence gates, not a hand repair diagram.


## Evidence table and cumulative design

| Level | Representative retained field | Limits |
| --- | --- | --- |
|Input/config |Exact request/source/configuration hashes |Intent is not effective state |
|Lookup/link |Namespace/interface/source/table/neighbor/capture scope |Not socket/HTTP acceptance |
|TCP |Observed handshake or unavailable/failed stage |Not TLS/body truth |
|TLS/HTTP |Identity policy/status/resource |Not exact result/correlation |
|Application |Independent schema/id/exact body predicate |Not population reliability |
|Lifecycle |Owned readiness/child collection/cleanup and errors |No guarantee after uncontrolled power loss |

Actual fields remain absent until a released run. A proposed oracle is not a receipt. Safe evidence retains bounded metadata rather than credentials, raw secret-bearing headers or private keys. Logs/captures need size/hash/source identity and their own failure statuses.

## Exercises and complete solutions

**P1:** two causes of SYN-only client timeout? **Solution:** neighbor/forward loss and endpoint return failure are both possible, among others. Choose upstream/endpoint capture plus route/neighbor/readiness predicates to separate them. **P2:** health 200 but wrong inferenceid? **Solution:** health/status may pass while application correlation fails; preserve both outcomes and exact actual body.

**D1:** negative firewall test targets a nonexistent service. **Solution:** it cannot establish policy denial by itself. Provision a ready forbidden owned service and corroborate the specified hook/counter/path; missing listener is a competing mechanism. **D2:** successful second attempt overwrote first failure. **Solution:** retain separate immutable source-bound attempt receipts and the original failure stage/prefix. A correction/new run is new evidence, not a rewrite.

**G1:** design a minimal incident record. **Solution:** case/source/input/config identity, authority/topology, exact observation point, readiness/raw statuses/bounds, competing hypotheses, independent expected predicate, actual outcome or unavailable reason, narrow owned repair, allowed/denied/response retest and cleanup/error ledger. Use first-error retention with secondary cleanup failures. **G2:** design future inference diagnosis. **Solution:** separate resolver/transport/TLS/HTTP from request schema/id, model computation/queue and output validation. Link the actual Transformer computation and harness transport references; serving performance/project implementation remains future. Never infer “no compute/no usage” solely from local socket timeout.

## Additional evidence exercises and full solutions

**P3:** Endpoint SYN capture valid but RPF readback unavailable: remove source-validation hypothesis? **Solution:**no. Link ingress precedes source validation/TCP matching; unavailable readback proves no effective-zero setting. Retain both validation and return hypotheses and obtain a discriminating scoped observation.

**P4:** Fresh requested rule selectsS2, old flow reportsS1, both exact bodies: contradiction? **Solution:**not necessarily; retained bindings/pools can differ from fresh selection. Name flow identity and actual peer/body, then compare against the proper existing/fresh contract.

**D3:** A failed capture file is empty and counted as no egress. **Solution:**absence was not observed under a valid capture. Mark unavailable with exit status/readiness/scope and keep hypotheses. An expected denial cannot pass merely because an observer failed.

**G3:** Design a reversible SSH/network incident record. **Solution:**freeze source/CLI/config/authority/topology, setup and identity readiness, exact requester/peer/flow, observation statuses/bounds, independent expected predicates and actual partials. Choose narrow owned change, preserve first/cleanup failures, stop admission, retest allowed/denied/body and effective rollback. No host or guest operation is authorized by this source design.


## Checkpoint and remaining work

For one case, draw request/reply owners, name two hypotheses and the exact observation that separates them. Explain one unavailable predicate, one failed request that must remain preserved and one repair scope. The diagnosis panel follows this complete casebook. Current source supplies ten units, not a complete production networking curriculum, native lab result or canonical publication. Future C servers, DHCP/DNS/VPN/runtime-specific container/load-balancer projects need separate full implementations and release/acceptance.
