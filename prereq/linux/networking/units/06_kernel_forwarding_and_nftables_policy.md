# NET-F — Kernel forwarding, hooks and packet policy

Source02 expanded candidate (2026-10-06; full Source01 prose retained). Prerequisites: [bidirectional routes](02_frames_neighbors_and_bidirectional_routes.md), [transport](03_sockets_tcp_udp_and_stream_contracts.md), [SSH's separate connection model](05_ssh_forwarding_and_connection_ownership.md). Next: [translation and replies](07_nat_conntrack_and_inverse_reply_paths.md). All rule/counter outcomes are declared examples, not a firewall run.

## Goals and mental model

The kernel owns packet delivery and passes packets through configured decision points. A **hook** is a place in that path; a **base chain** attaches policy at a hook with a priority. A regular chain needs a call/jump from a reached chain. A **table** groups nftables objects in a family such asip,ip6 or inet. Names like “filter” alone do not install enforcement; family/type/hook/priority/policy do. A packet can be locally delivered, forwarded, or generated locally, and each path encounters different hooks.

For the declared routed IPv4 template: ingress→prerouting processing→route selection→INPUT if local or FORWARD if routed→postrouting for egress. Locally generated packets instead use local route/output processing and postrouting, with route reassessment where applicable to configured transformations. There is no external ingress prerouting simply because an application connects to a local published address. The exact kernel/chain features must be frozen for implementation.

Read “FORWARD accept for TCP destination 10.20.0.2:8000” as a verdict at that routed enforcement point, not an application approval. NAT can change fields before a later chain matches them; the field values at each hook must be named. A counter observes a reached matching rule, not every packet the author wished it matched. A missing count can mean wrong chain/hook/family/tuple, no traffic, or failed observation.

**Conntrack** records flow relationships with original/reply tuples and states used by policy/NAT. “Established” means tracked flow state under its selected implementation, not a verified HTTP body, authenticated caller or universal security proof. Invalid/untracked cases need explicit policy. A successful earlier base-chain accept can still encounter a later base-chain drop. For equal priorities the model does not invent deterministic ordering; distinct priorities are declared when order matters.

## Translation practice

“INPUT permits the router's published port, therefore backend forwarding works”: after DNAT selects a backend, routing uses FORWARD. “NAT admits traffic”: translation and filtering are separate. “Forwarding enabled in IPv4 means IPv6 works”: IPv6 state/routes/NDP/policy must be specified independently. “One accept means no later rule can drop”: define subsequent chain/hook ordering. These corrections identify the actual enforcement point instead of trusting a rule's label.

## Ordered policy as a path program

A chain **policy** is the default verdict when that base chain is reached and no terminal rule determines another outcome. A regular chain does not acquire a hook simply by its name. **Accept** ends this chain's rule evaluation but cannot erase later eligible base-chain enforcement. **Drop** terminates the modeled path. **Return/jump/goto** have specific calling semantics and are outside this small two-base-chain control; unsupported verdict text is refused rather than guessed.

The ordered-filter model fixes a routed IPv4 flow through R, two distinct FORWARD priorities 0 and10, a ready listener and explicit source/port fields after any declared DNAT. Each chain can have a matching service permit, a matching established-state permit, no match/default policy or a drop. It records reached/matched counters under a one-packet hand trace. Counter arithmetic is not a capture or permission proof for arbitrary traffic. The selected conntrack state is a premise, not a reconstructed real tracker.

Hypothetical guest inspection `nft list ruleset` reads policy, while `nft -c -f OWNED_CANDIDATE` checks a selected candidate without applying it; `-c` is syntax checking and `-f` names its input file. They remain unexecuted. Atomic rule transactions, effective readback, fresh-flow identity and application acceptance are separate gates. A valid syntax file can still express the wrong hook or tuple policy.

## Worked cases

### F-01 — Three path owners

Declare router R outside 198.51.100.1, inside 10.20.0.1 and backend S 10.20.0.2. External E can target R's own 9000 or S:8000; R's own process can originate a connection to S.

| Origin/destination | Core path | Socket owner |
| --- | --- | --- |
|E→R:9000 |prerouting→local route→INPUT |R local service |
|E→S:8000 via R |prerouting→route→FORWARD→postrouting |S service |
|R process→S:8000 |local route/output→postrouting |R client/S service |

INPUT counters cannot establish forwarded acceptance; FORWARD counters cannot explain an untransformed local R connection. Inspect the actual destination after earlier transformations and the namespace owning the chain. An nft ruleset in another namespace is not evidence about this R path.

### F-02 — Ordered forwarding enable and readback

In the future offline guest, enable IPv4 forwarding only in R before applying final dependent settings, because documented ip_forward transitions can reset settings. Then apply/read R's final all/per-interface rp_filter/send_redirects and forwarding values. Endpoints remain nonrouters. IPv6 forwarding/accept_ra policy is separately frozen.

| Stage | Required effective state | Why |
| --- | --- | --- |
|Enable R forwarding |R IPv4 forwarding 1 |Select router behavior first |
|Final router settings |Read exact all/interfaces |Do not trust values set before a reset |
|Endpoint control settings |E/S all/actual ingress rp_filter 0 |Isolate later missing-reply controls |
|Per phase |Read forwarding/routes/policy |Mutation intent is not effective evidence |

No host sysctl command is authorized. A rule file describing forwarding does not establish that the kernel enabled it. The allowed response predicate requires the full path, not just one boolean.

### F-03 — DNAT changes the fields and hook choice

E 198.51.100.2:45000 contacts R 198.51.100.1:8080. Prerouting DNAT changes destination to S 10.20.0.2:8000. R's route now selects its inside egress and FORWARD path.

| Boundary | Source→destination | Relevant policy |
| --- | --- | --- |
|Before DNAT |E:45000→R:8080 |Original published tuple |
|After DNAT |E:45000→S:8000 |Route selects S |
|FORWARD |E:45000→S:8000 |Permit translated backend tuple |
|S ingress |E:45000→S:8000 |Endpoint listener/policy/reply route |

A rule allowing INPUT destination R:8080 does not replace FORWARD permission for S:8000. If FORWARD still drops, a ready backend plus correct DNAT can coexist with no complete response. Counter/log scopes at the right hook differentiate wrong-policy placement from a down backend.

### F-04 — Accept followed by a later drop

Declare two FORWARD base chains with distinct priorities 0 and 10. Chain 0 accepts the fixed flow; chain 10 drops the same flow. The first accept does not erase later enforcement. Under this explicit ordered template the packet is ultimately dropped, and the appropriate later counter records it.

| Chain/order | Match | Verdict | Next consequence |
| --- | --- | --- | --- |
|priority 0 |Fixed backend tuple |accept |Continue eligible later base-chain processing |
|priority 10 |Same tuple |drop |No forwarded packet reaches S |

Do not infer this order from two equal priorities or textual listing alone. Apply the declared single reviewed fixture ruleset atomically and read it back before using this control. Extra managers/unseen base chains invalidate the initial fixed-policy attribution.

### F-05 — Original/reply tracking versus application result

No-NAT flow C 10.10.0.2:45000→E 198.51.100.2:9000 has original tuple C:45000→E:9000 and reply E:9000→C:45000. A rule admitting tracked established replies can permit return packets under the fixture's tracker/path. It does not validate EXTERNAL bytes, caller identity or request correlation.

If the app returns wrong bytes after a completed handshake, transport/policy can be correct while the application predicate fails. Record both outcomes. For invalid or deliberately untracked traffic, do not assume the established rule matches; define how those states are handled and inspect the actual tracker/counters under released capability. This finite source excludes every complex helper/fragment/offload behavior.

### F-06 — Asymmetric source validation

Declare ingress eth0 receives a packet from X but the selected best reverse path to X is eth1. Strict rp_filter 1 can discard it on the failed reverse-interface check even if the forward destination route exists. Loose mode 2 checks source reachability rather than requiring that best-interface match, but can still reject an unreachable source. Effective setting is max(all,actual ingress), so all 1/interface 0 is not disabled.

For the missing-reply controls, E/S all and actual ingress are both 0, with effective readback 0 and original-source route absence each phase. That deliberate isolated setting prevents source validation from becoming the earlier fault. A link capture can still see a SYN that the kernel later discards; label the observation separately from TCP matching. This lesson is mechanism reasoning, not a recommendation to disable reverse-source checks on production hosts.

### F-07 — IPv6 mechanisms require their own permission

Declare IPv6 forwarding and explicit 2001:db8 routes plus scoped NDP/required ICMPv6. An application TCP permit cannot replace neighbor solicitation/advertisement needed to resolve the next hop. Omitting required Packet Too Big return traffic can break later large transfers even when a handshake succeeds.

| Traffic role | Needed interpretation | Not established by |
| --- | --- | --- |
|NDP |Local next-hop discovery |TCP service allow |
|TCP handshake |Transport establishment |Neighbor response alone |
|Packet Too Big |Path-size feedback |A small successful request |
|Exact response |Application success |One control-message permit |

Use explicit family/scope/types and denied application controls; “allow all ICMP everywhere” is not derived from this requirement. IPv4 NAT fixtures cannot be called full IPv6 coverage.

### F-08 — Counter/readiness evidence can fail

The owned R ruleset has a dedicated denied 9001 counter and E:9001 is a real ready forbidden listener. A requester times out; the counter increases under the declared rule while ingress is captured and expected egress is withheld. Together these support this fixed drop mechanism. If the capture helper itself exits with permission denial, absence of recorded egress cannot serve as proof of no packet.

Freeze before/after counter scope and fresh flow identity. Aggregate counters across unrelated traffic cannot identify one request. NAT-selection counts also differ from total packet counts, which NET-G explains. A syntax-check pass supplies only accepted ruleset syntax; effective readback and behavioral/application predicates remain separate. Preserve raw helper/requester status, unknowns and the first failure.

### F-09 — Two policies and three possible verdict paths

First chain matches service8000 and accepts. Later chain has no match and default drop: the packet is dropped. Change only the later default to accept: filter path admits it. Change the first rule to drop: the later chain is not reached at all. Do not increment its counter as though every imagined rule saw every packet.

| Chain0 | Chain10 | Final filter result / reached counters |
| --- | --- | --- |
|Matching accept |No match, policy drop |Drop /chain0 match1, chain10 match0 |
|Matching accept |No match, policy accept |Admit /same match counts |
|Matching drop |Any declared rule |Drop /chain10 not reached |

On admitted paths, S must independently match the translated socket and have a reply route. A server wrong body does not alter the earlier filter verdict. A one-packet counter trace excludes unrelated traffic, retransmissions and manager-added chains.

### F-10 — Established is a field of tracked state, not user permission

Declare an established reply S8000→C45000 under a real chosen tracker relationship. A matching state permit admits it at the selected chain; an otherwise identical packet declared new does not match that state-only rule. Invalid/untracked traffic also needs its own explicit contract. A forged state string in the UI is only a hand input, not evidence a real kernel classified the packet.

If an application requires authenticated reader access, conntrack established cannot replace that application check. Network/state policy may admit bytes from a permitted peer while HTTP rejects authorization. Retain tracker original/reply tuple identity and a ready forbidden service for policy controls; otherwise a missing listener or wrong state attribution can imitate a deny outcome. The model does not implement helpers, related ICMP parsing or every fragment/offload feature.

### F-11 — Match the tuple visible at the actual hook

E45000→R8080 is transformed in prerouting to E45000→S8000. A FORWARD rule matching destination port 8080 will not match the current8000 field in this fixed path. A rule intending original destination needs a specifically supported original-tuple/conntrack expression, not an assumed unchanged port.

| Evidence location | Tuple | Wrong inference |
| --- | --- | --- |
|External wire |E45000→R8080 |Every later hook still sees8080 |
|FORWARD |E45000→S8000 |INPUT R8080 admits this path |
|Backend reply |S8000→E45000 before inverse |Original published source already present |

With source translation too, backend sees R-inside instead of E. State which original or current identity a rule enforces. Apply/read only an owned exact guest transaction after release, and keep application identity independently authenticated.

### F-12 — Maximum source validation and a truthful counter absence

Ingress s0 has rp_filter0, all has 1. Effective maximum is 1, so the supposed disabled-source-validation control is false. Correcting only an interface value cannot isolate missing-return behavior. The RN-09/RN-10 control requires all 0/s0=0/effective0 plus original E-route absence/readiness each phase; source validation can otherwise reject before the socket.

A failed `nft` read or capture with no permission produces unavailable counters/packets. It does not establish count 0 or no SYN ingress. If a counter is successfully read as zero, competing causes include unmatched tuple, wrong hook/namespace or no request. Retain observation status and scope before using numerical absence. R forwarding transitions precede dependent settings; E/S controls are isolated experiment predicates, not a blanket production recommendation.


## Exercises and full solutions

**P1:** DNAT R:8080→S:8000; which hook sees routed backend traffic? **Solution:** after transformation/routing, FORWARD with destination S:8000. INPUT alone is insufficient. **P2:** all rp_filter 2/interface 0, unreachable source? **Solution:** effective 2; loose check can discard the incoming packet before TCP. It is not the validation 0 missing-reply control.

**D1:** priority 0 accept then priority 10 drop reported allowed. **Solution:** later base-chain drop still defeats the path in this ordered template; name its counter/evidence. **D2:** capture process failed but denial report treats empty file as packet absence. **Solution:** capture evidence is unavailable; retain helper stderr/status, refuse that predicate and do not manufacture acceptance.

**G1:** design a ruleset-change boundary. **Solution:** own offline R tables, freeze exact candidate and validate syntax there, apply as an atomic reviewed transaction, read effective state, use fresh case flows and console recovery. Never unscoped flush an unknown host. Atomic rule application does not reset old conntrack or prove application health. **G2:** design a policy test. **Solution:** ready allowed and forbidden services, fixed source/dest/protocol, correct hook/family counters, bounded captures with readiness, exact allowed response and specified denied mechanism. Failure of setup/capture/body fails its own stage rather than becoming a deny pass.

## Additional policy exercises and full solutions

**P3:** First chain service accept, later chain default drop with no match: final verdict? **Solution:**drop; first match counter1, later matching-rule counter0, later chain still reached. Record the default-policy verdict separately from a nonexistent matching-drop count.

**P4:** Chain0 established-only, state new, policy accept; later accepts: admitted? **Solution:**yes under these declared policies, but not by the state rule. A default accept can admit a nonmatching new packet; naming the rule “established” does not change its base policy.

**D3:** Interface0 is treated as effective RPF0 while all 2. **Solution:**maximum2 remains effective. Loose source reachability can reject an unreachable source; the missing-reply attribution lacks its required controls. Read both values and original-source routes each phase.

**G3:** Design denied-path evidence. **Solution:**ready forbidden owned listener, exact request identity/source, correct hook/visible tuple, observation readiness/exit status, dedicated rule/default attribution and bounded captures in both directions. Setup or observation failure is its own failure, never a passing deny predicate. Include exact allowed-body positive and owned cleanup.


## TCB, checkpoint and limits

Actual enforcement is the guest kernel/netfilter path plus endpoint/application policy. The trusted computing base (TCB), the components whose correct behavior the argument depends on, includes nftables/netlink tools, owned configuration, conntrack implementation and observations/supervisor. CAP_NET_ADMIN operates in a specific authorized context; the teaching source grants no privileged run. The kernel-hooks panel follows all cases; explain three paths, field changes, two-chain verdict and asymmetric validation before using it. Primary support: carried S08/S20 and [nftables project manual](https://netfilter.org/projects/nftables/manpage.html), rechecked 2026-10-05. Guest versions/offload/extra chains remain future frozen inputs.
