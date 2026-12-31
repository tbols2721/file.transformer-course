# NET-G — NAT, published ports and the entire return path

Source02 expanded candidate (2026-10-06; full Source01 prose retained). Read [hooks/tracking](06_kernel_forwarding_and_nftables_policy.md) first, then [topology ownership](08_namespaces_links_vlans_and_container_paths.md). Consult [the isolated routing/NAT protocol](../labs/ROUTING_NAT_PROTOCOL.md) after the cases. Every port/MAC/tuple is declared; no NAT rule or connection was executed.

## Definitions, goals and mental model

**Destination NAT (DNAT)** changes a destination address/port at a selected transformation point. **Source NAT (SNAT)** changes source fields. **Masquerade** is a source-translation choice based on the egress-interface address under its implementation, rather than this unit's fixed SNAT literal. **Redirect** is a destination-translation mechanism toward a local context under specified hooks/families. None creates an application listener or supplies an allow rule.

A new flow’s first packet selects its NAT binding at the configured NAT hook; subsequent packets use the tracked relationship. Filtering, tracking confirmation and application acceptance are separate gates, so this selection statement is not a claim that NAT grants permission. The return direction applies inverse transformations so the initiator sees the peer it originally contacted. This relationship requires the reply to traverse the translating context. An unrelated path or state loss cannot be repaired merely by drawing a reverse arrow. Original and translated tuples must be labeled at observation points, including the response. Actual NAT may retain or choose a source port; fixed ports in the hand model are explicit assumptions, not an allocation promise.

Read `E45000→R8080 ; DNAT→S8000 ; SNAT source R46000` as a sequence of field transformations, not three TCP connections. Unlike SSH-L, this packet path has one tracked TCP flow whose visible fields differ by boundary. The backend's visible IP source can change under SNAT, losing network-layer client-source visibility. Application identity needs an independently trustworthy mechanism; an untrusted request header cannot retroactively prove the original caller.

For all cases, a complete HTTP response requires the ordinary handshake and accepted request first. Link SYN ingress alone establishes neither socket matching nor HTTP acceptance. Missing-reply controls explicitly fix/read endpoint all/actual-ingress rp_filter 0, effective maximum 0, and original-source route absence/rules/all tables **each phase**, including their SNAT positive pair. R's forwarding enable precedes final dependent settings/readback. The trusted computing base (TCB) includes kernel routing/netfilter/conntrack, configuration, backend protocol and supervisor/evidence parser; every extra unreviewed manager or chain breaks the single-fixture premise.

## Translation practice

“DNAT forwards bytes like SSH”: the tracked original packet fields are transformed; a proxy instead terminates/opens separate connections. “SNAT solves every route”: R still needs its routes/policy/neighbors and S needs a route to the translated source. “NAT rule edited, existing flow changed”: existing tracked bindings can retain the prior selection. “Counter is all translated packets”: NAT-selection hits concern binding selection under the declared implementation, not an arbitrary per-packet total.

## A complete translation binding ledger

A **binding ledger** names flow identity, original tuple, selected backend, source translation/address/port and inverse reply relation. The new ledger control fixes published flows F1 and F2. Original F1 uses E45000→R8080 and retains backendS1 plus SNATyes/46000. Current requested rules may nameS2, no-SNAT or47000; those requests do not mutate F1. F2 has its distinct E45001 tuple and selects the current rule. Binding absence/expiration is not migration: a new flow must be identified as new.

Derive reply inversion in reverse conceptual order: restore the original reply destination for source translation, route toward that initiator, then restore the original published source endpoint for destination translation. Actual hook processing must match the selected implementation; the diagram is not an instruction to install arbitrary reverse rules. Server-visible translated source is a transport identity, not an authenticated original-user claim. The ledger reports route/bypass and handshake/body gates separately from binding selection.

## Worked cases

### G-01 — Routed baseline, no translation

Declare C 10.10.0.2:45000→E 198.51.100.2:9000 via R 10.10.0.1/198.51.100.1. E has explicit return route 10.10.0.0/24 via R; allowed policies/listeners/neighbors and forwarding are declared. Expected fixed body EXTERNAL newline is an application predicate.

| Boundary | Request tuple | Response tuple | Route owner |
| --- | --- | --- | --- |
|C link |C:45000→E:9000 |E:9000→C:45000 |C default/R connected return |
|R external |C:45000→E:9000 |E:9000→C:45000 |R connected egress/return |
|E local |C:45000→E:9000 |E:9000→C:45000 |E explicit original-source route |

Only link headers/TTL change. A valid route table still requires endpoint/TCP/application gates. Native evidence must record actual peer/body and both path directions.

### G-02 — Missing external reply route, then scoped SNAT

Remove only E's explicit C-subnet route. Verify no alternate/default/policy-selected route to C and effective E rp_filter 0 from all/actual-ingress readback before each no-SNAT/SNAT phase. No-SNAT can show SYN ingress and predicted allowed TCP matching, but E cannot route SYN-ACK to C: no complete handshake or accepted HTTP request/body. This is RN-04, not a handler that accepted HTTP and failed to answer.

Add scoped R source translation on rE for this C→E:9000 flow, hand-select port 46000. E now replies to its connected R address even while the route to original C remains absent.

| Boundary | Request | Response |
| --- | --- | --- |
|Before SNAT |C:45000→E:9000 |After inverse: E:9000→C:45000 |
|R external /E |R 198.51.100.1:46000→E:9000 |E:9000→R 198.51.100.1:46000 |

RN-05 predicts complete handshake, accepted request and exact `EXTERNAL\n`; inverse destination restores C:45000. Server-visible source changes to R. Actual selected port and response are future observations.

### G-03 — DNAT-only backend publication

Declare E 198.51.100.10:45000 contacts R 198.51.100.1:8080, mapped to S 10.20.0.2:8000. R inside 10.20.0.1 routes/permits that backend flow; S defaults via R. No SNAT.

| Stage | Tuple | Decision |
| --- | --- | --- |
|E wire /original |E:45000→R:8080 |E on-link R neighbor |
|After prerouting DNAT |E:45000→S:8000 |R route selects inside/FORWARD |
|S ingress |E:45000→S:8000 |Allowed socket/policy; sees E source |
|S reply via R |S:8000→E:45000 |S default needed for off-link E |
|R external after inverse DNAT |R:8080→E:45000 |Restore published source peer |

The reply table applies to SYN-ACK and later data, not proof an HTTP request already arrived. Input-to R permission cannot substitute for FORWARD. Publication mapping creates no S listener or caller authorization.

### G-04 — Backend missing reply and both transformations

In G-03 remove S default, confirm absent E route/rules/tables and effective S rp_filter 0 each no-SNAT/SNAT phase. No SNAT allows declared SYN ingress/predicted socket matching but no SYN-ACK return, handshake or accepted HTTP body: RN-09. Add scoped SNAT source R-inside 10.20.0.1:46000 for this exact DNAT flow; verify S's connected route to R.

| Transformation | Request direction | Return direction |
| --- | --- | --- |
|Original |E:45000→R-out 8080 |Final R-out 8080→E:45000 |
|DNAT |E:45000→S:8000 |Inverse DNAT restores reply source R-out 8080 |
|SNAT |R-in 46000→S:8000 |Reply S:8000→R-in 46000 |
|Inverse SNAT |Not a separate outgoing request |Restore reply destination E 45000 before external routing |

RN-10 predicts complete handshake and exact `BACKEND\n` with the changed S-visible source. Original E route remains absent; the connected translated-source route is what enables return. Captures/tracker tuples and body are required later, not synthesized here.

### G-05 — A mapping without forwarding permission

Keep G-03 DNAT and ready S:8000 but remove only the backend FORWARD permit. Original wire tuple reaches R; translated destination chooses S; default policy drops at FORWARD. The backend link has no allowed forwarded packet under this fixture.

| Gate | State | Outcome |
| --- | --- | --- |
|DNAT selection |Present |Destination field changes |
|Route to S |Present |Selects forwarded path |
|FORWARD permit |Absent /specified drop |Blocks path |
|S listener |Ready |Cannot repair missing upstream permission |

Use a dedicated drop counter and ready forbidden/allowed controls. A timeout without these predicates cannot uniquely establish this hook. A wrong INPUT-only permit produces the same incomplete-response symptom for a different intended-policy error.

### G-06 — Hairpin same-LAN reply bypass

Declare C 10.20.0.3:45000 and S 10.20.0.2 share an Ethernet; C contacts R's outside 8080. DNAT makes destination S:8000 but retains source C. S can reply directly over the LAN to C from S:8000, bypassing R's inverse DNAT. C's connected flow expected R-out 8080, not S:8000.

| Variant | Backend request /reply | Client-visible consequence |
| --- | --- | --- |
|DNAT only |C:45000→S:8000; direct S:8000→C:45000 |Unexpected reply source peer |
|Scoped SNAT to R-in 46000 |R-in 46000→S:8000; S:8000→R-in 46000 |R applies inverse maps; final R-out 8080→C:45000 |

This derivation depends on same-LAN direct return and explicit R path. Other routing designs can preserve return through R differently. Do not turn this table into an unrestricted subnet-wide SNAT recipe or claim every container hairpin implementation behaves identically.

### G-07 — Existing binding versus fresh flow

Tracked flow F1 E:45000→R:8080 initially selects S1:8000. Change the owned DNAT selection to S2:8000. F1 can retain S1 binding; a distinct fresh flow F2 E:45001→R:8080 selects S2 under the new rule.

| Flow | Original tuple /creation | Binding | Reply visible to E |
| --- | --- | --- | --- |
|F1 |E:45000→R:8080 before edit |S1:8000 |R:8080→E:45000 |
|F2 |E:45001→R:8080 after edit |S2:8000 |R:8080→E:45001 |

Do not label a second request on the same persistent connection a fresh mapping. Freeze protocol keepalive/reconnect behavior and record actual source tuples/tracker identities. Removing all unrelated conntrack state is unauthorized; a newly owned namespace can be recreated between cases under the fixture lifecycle.

### G-08 — Port collision and observed allocation

Declare two original C sockets 45000/45001 translated toward the same E:9000. If a selected external tuple is unavailable under the NAT policy, a mapping can choose another source port. For the hand model explicitly assign 46000 and 46001; they produce distinct reply destinations at R.

| Original | Declared external | Inverse destination |
| --- | --- | --- |
|C:45000→E:9000 |R:46000→E:9000 |E:9000→C:45000 |
|C:45001→E:9000 |R:46001→E:9000 |E:9000→C:45001 |

The tuple, not a universal unchanged port assumption, disambiguates response state. Real selection can differ and must be recorded. If state is absent/expired, an incoming packet addressed to the old translated port does not establish the old application connection or a valid inverse relationship.

### G-09 — Local-origin output versus external prerouting

External E→R:8080 enters R prerouting; R's own requester→R-out 8080 is local-origin traffic and does not traverse external ingress prerouting. A rule installed only at that ingress cannot be assumed to publish the same backend for R-local clients.

| Origin | Relevant transformation path | Required separate evidence |
| --- | --- | --- |
|External E |Ingress prerouting DNAT→route/FORWARD |External tuple,backend route/counters |
|R-local process |Local route/output transformation where declared |Actual local destination/rerouting/hook and socket path |

A separately specified output DNAT or local proxy design can address the local case; this source does not install one. Redirect chooses a local target under the chosen hook/family semantics and still requires a local listener/policy. Name the concrete mechanism rather than expecting “published” to mean identical behavior for every origin.

### G-10 — Masquerade, identity and expiration

Replace fixed SNAT 198.51.100.1 with a declared masquerade egress-address selection. If the egress address is different in a future topology, the selected translated source differs; a static literal rule and masquerade are not interchangeable descriptions. Neither removes R's need for route/filter/neighbor state.

After a connection's tracking state is no longer valid under the configured lifetime, an old reply tuple cannot be treated as a retained active binding merely because a rule still exists. A new flow may select a new port/backend. Exact state expiration and address-change behavior belong to the frozen guest/version, not a guessed universal timer. Server-visible source R authenticates no original E identity. For an inference API, require authenticated application correlation/authorization instead of recovering client truth from a forged header. No measured connection lifetime or serving result is supplied here.

### G-11 — Two simultaneous complete bindings

F1 existed before the rule change: E45000→R8080 maps to R-in46000→S1:8000. F2 is fresh after requesting backendS2 and source port 47000: E45001→R8080 maps to R-in47000→S2:8000. With connected backend replies and all other fixture gates, both can complete while serving different backends.

| Flow | Backend-visible request | Reply before inversion | Final reply |
| --- | --- | --- | --- |
|F1 |R-in46000→S1:8000 |S1:8000→R-in46000 |R8080→E45000 |
|F2 |R-in47000→S2:8000 |S2:8000→R-in47000 |R8080→E45001 |

A BACKEND marker shared by S1/S2 cannot identify which row was used; retain actual peer/tracker evidence in a later run. The client source ports and complete translated tuples disambiguate these relationships. No current-rule text alone proves either effective existing binding.

### G-12 — Remove requested SNAT while original binding survives

Current rule requests S2/no-SNAT/47000. F1 still has S1/SNATyes/46000 and can return via the backend's connected R-in route. F2 selects S2 and retains original E45001; if S2 has no original E route with all/actual-ingress/max 0, its SYN-ACK cannot return. A rule edit has created different future and existing outcomes, not repaired every connection.

| Flow | Selected source /target | Missing original-source route effect |
| --- | --- | --- |
|Existing F1 |R-in46000 /S1 |Connected translated-source reply can work |
|Fresh F2 |E45001 /S2 |No complete ordinary handshake/HTTP |

The failure oracle distinguishes link SYN ingress from expected socket matching and application acceptance. Read original-source route absence and validation settings every proposed phase, including positive F1. Do not silently assume S2 was provisioned: it remains a declared second-backend model unless a separate fixture is released.

### G-13 — Mapping uniqueness and a false port-preservation story

Two clients cannot use one identical translated TCP endpoint pair toward the same backend as two distinct active modeled flows. Declared F1 maps source 46000, F2 source 47000. If a requested policy would collide, the real allocator's choice depends on tracker/implementation state; this teaching ledger refuses to claim an observed allocation from the UI. Distinct original tuples alone do not guarantee translated port preservation.

The return S8000→R46000 selects F1's inverse relation, not whichever current rule the reader prefers. A packet to an expired translated tuple cannot attest a living old application operation. A future flow-reset procedure must own exact namespace/tracker identities; it cannot flush unrelated host connections to make a hand prediction match.

### G-14 — Client identity with hairpin and a proxy alternative

Hairpin C shares S's LAN. DNAT-only sends C45000→S8000; S can directly reply S8000→C45000, bypassing R and presenting an unexpected peer. Scoped sourceR-in46000 instead causes S to return through R, allowing final published R8080→C45000. Source identity at S has changed.

An application proxy alternative would open separate connections and needs its own authenticated caller metadata contract; it is not the same one-flow ledger. Header text saying “original-client=C” is forgeable unless a trusted component verifies/protects it. Derive network and application identities separately, define which caller operation is authorized, and preserve changed server peer with the exact response. This is a design comparison, not a general claim that NAT or proxy forwarding recovers original client trust.


## Prediction, debugging and design solutions

**P1:** Derive the G-04 final reply. **Solution:** S:8000→R-in 46000 arrives; inverse SNAT restores destination E:45000; routing chooses the external interface; inverse DNAT restores source R-out 8080. E sees R-out 8080→E:45000, its original peer.

**P2:** What body can RN-09 accept? **Solution:** None. Fixed endpoint validation 0 and absent return route prevent SYN-ACK return and the ordinary handshake, so there is no accepted HTTP request/body. SYN link capture establishes an earlier claim, not socket matching or application receipt.

**D1:** The rule changed but F1 still reaches S1. **Solution:** An existing binding can persist. Use the separate fresh F2 tuple and retain both flow identities and actual target observations.

**D2:** Source port 45000 is asserted unchanged without capture. **Solution:** Port selection depends on implementation and state. Label the hand assumption and record actual translated ports; a response must be related through its tracked tuple rather than a guessed universal port-preservation rule.

**G1:** Retain original client identity while SNAT is needed. **Solution:** Network-layer identity at S changes. Design authenticated application identity/context through a trusted terminating component or a declared end-to-end credential. Do not trust an arbitrary forwarded header. Define who verifies, signs or protects metadata and which caller operations are allowed.

**G2:** Specify the minimal RN-04/05 and RN-09/10 protocol. **Solution:** Freeze addresses, listeners, policy and forwarding order. Read endpoint all and actual-ingress settings, effective maximum 0 and original-source route absence each phase; verify the translated peer's connected return route. Use fresh flow tuples, capture readiness, counters, tracker state and independently declared exact EXTERNAL/BACKEND bodies on positives. Negative handshake/body absence needs attribution through failed return-path predicates, not an unavailable capture. Preserve the failed attempt and cleanup failures.

## Additional binding exercises and full solutions

**P3:** Current S2/no-SNAT, no backend route toE; F1 original S1/SNAT/46000, F2 fresh: which can complete? **Solution:**F1 can return to connected R-in under other ready gates; F2 cannot return SYN-ACK to E. Existing current binding is retained; new rules govern the distinct fresh flow.

**P4:** S2 replies from 8000 to R-in47000 for F2 E45001→R8080. Final visible reply? **Solution:**inverse SNAT restores destination E45001; inverse DNAT restores source R8080, giving R8080→E45001. No separate response TCP connection was created by those maps.

**D3:** Shared BACKEND body is used to claim F1 migrated toS2. **Solution:**body marker is non-discriminating. Require actual target/peer/tracker tuple and original flow identity; a requested rule and same marker cannot establish migration.

**G3:** Design source-identity retention with necessary SNAT. **Solution:**preserve original/translated tuples as transport evidence, then use independently authenticated application credentials/correlation under a trusted verification path. Specify proxy/header signing/verification only if that component is truly in the TCB; do not trust caller-supplied metadata by default. Retest response and forbidden caller operation separately.


## Checkpoint and limits

Draw all four boundaries in one DNAT+SNAT exchange and the bypass in hairpin. Explain why a listener, NAT binding, FORWARD verdict, complete handshake and exact body are different claims. The nat-reply panel follows the complete cases. [nftables primary manual](https://netfilter.org/projects/nftables/manpage.html) and carried S08/S20 support kernel interfaces; the tables derive this explicitly declared topology. IPv6 no-NAT, bridges/VLANs and MTU extensions remain separately frozen lab cases, not RN-01–14 runtime coverage.
