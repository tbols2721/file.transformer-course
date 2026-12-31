# NET-B — Frames, neighbors and the reply route

Source02 expanded candidate (2026-10-06; full Source01 prose retained). Read [address arithmetic](01_address_bits_and_prefixes.md) first; next read [sockets](03_sockets_tcp_udp_and_stream_contracts.md). Every path is a declared model, not an observed capture. MAC labels below are illustrative identities, not collected hardware addresses.

## Prerequisites and learning goals

Know prefix membership and namespace names. A network **interface** is a packet endpoint such as Ethernet eth0, loopback lo or a veth end. A **link** is a declared medium/domain over which neighboring interfaces exchange frames. A **frame** carries a packet across one link. A packet's IP destination can be remote even when its frame destination is a nearby gateway. You will trace distinct frame and packet endpoints in both directions, explain ARP/NDP scope, derive route selection and isolate a missing reply without treating one captured SYN as a completed application request.

## Mental model, notation and route algorithm

Routing is a sequence of locally owned decisions. Each sender selects a route in its own context. A route can indicate local delivery, directly attached destination, or an off-link destination reached through a gateway. For an Ethernet egress, neighbor resolution finds the selected next hop's link address. The router constructs a new link header, keeps the final IP endpoint pair unless translation is explicitly declared, and reduces TTL/hop limit. It does not forward an Ethernet frame unchanged through all routed links.

Read `198.51.100.16/28 via192.0.2.1 deveth0` as “the selected table reaches this prefix through gateway 192.0.2.1 on eth0.” A **default** /0 covers destinations lacking a more specific matching route. Within the declared selected table, choose the longest matching prefix first; metrics compare eligible alternatives, not arbitrary less-specific prefixes. **Policy routing** can choose a table based on other inputs such as source or mark; longest-prefix reasoning must name that selected table. Multipath/VRF are outside the basic panel's finite route templates.

IPv4 ARP asks for a neighbor's link address on its own link. IPv6 NDP uses ICMPv6 discovery and on-link/router information. An IPv6 address's written /64 alone is insufficient to infer every implementation's on-link state; the examples declare on-link routes. A link-local gateway needs its output interface, because `2001:db8::10` on two different links can name two different neighbors. No model claims ICMP discovery is cryptographically authenticated.

## Translation practice with solutions

“A resolves the remote server's MAC”: only if the selected route says that server is on this link; otherwise resolve the selected gateway. “R has a route to A, so S can reply”:S needs its own route, regardless of R's knowledge. “The packet's Ethernet destination is R, so its IP destination must be R”: frame recipient and final IP destination operate at different layers. “Lower metric always wins”: first name the selected table and longest matching prefix; only then consider comparable alternatives.

## Rule lookup, source identity and observation interfaces

A **routing policy database (RPDB)** is an ordered set of selectors/actions. In this lesson, lower numeric priority is considered earlier. A table lookup that yields no matching route can permit the next rule; a terminal prohibit/reject action is different from a table miss. An explicit throw route can continue policy lookup in the selected design. Do not merge every table into a universal longest-prefix contest. Source selection and source-based routing interact: distinguish a socket with an explicitly bound source from a probe that lets the stack choose one. The new finite control uses a supplied source; it does not implement Linux's complete source-address selection algorithm.

The policy model declares local rule 0, mark rule 100, source rule 200 and main rule 32766. Local delivery wins first. Mark1 selects table 200; source 192.0.2.10 selects table 100; other inputs reach main. Both specialized tables explicitly contain connected192.0.2.0/24. Their remote lookup can be route, miss or prohibit; miss continues, prohibit terminates. Main has an ordinary default through 192.0.2.1. Neighbor and reverse reachability remain later independent gates.

Hypothetical observation syntax uses only a future owned context:

```text
ip -n OWNED_A route get 198.51.100.20 from 192.0.2.10 mark 1
ip -n OWNED_A rule show
ip -n OWNED_A route show table 100
ip -n OWNED_A neigh show dev eth0
```

`-n` selects a named network namespace; `route get` requests a lookup, `from` preserves the source, `mark` supplies the policy mark, `table` selects an inventory and `dev` names a neighbor interface. These commands are unexecuted recipes; lookup output would still not establish frame, TCP or HTTP success.

## Worked cases

### B-01 — Routed IPv4 request and reply

Declare A 192.0.2.10/24, R-left 192.0.2.1, R-right 198.51.100.1, S 198.51.100.20/24. A/S default through their adjacent R addresses; R forwards with both connected routes. Policy and neighbors work. Source port 45000 and service 8080 are hand inputs.

```text
A -- left Ethernet -- R:left | routing | R:right -- right Ethernet -- S
```

| Owner / interface | IP tuple | Frame sender→recipient | Lookup |
| --- | --- | --- | --- |
|A /left output |A:45000→S:8080 |MAC-A→MAC-R-left |Off-link S; default gateway R-left |
|R /right output |A:45000→S:8080 |MAC-R-right→MAC-S |S prefix directly attached |
|S /right reply |S:8080→A:45000 |MAC-S→MAC-R-right |Off-link A; S default |
|R /left reply |S:8080→A:45000 |MAC-R-left→MAC-A |A directly attached |

A asks ARP for 192.0.2.1, not 198.51.100.20. Request and reply make four local route/neighbor decisions. Observing R's output alone establishes none of S's reply lookup or application behavior.

### B-02 — Direct neighbor on one link

Keep A 192.0.2.10 but put B 192.0.2.20 on the same declared Ethernet with A's connected 192.0.2.0/24 route. The longest matching route is connected; the next hop is B itself. A's ARP request names .20 and a declared reply learns MAC-B. B's reverse route finds A directly too.

| Direction | IP endpoints | Frame endpoints | Router? |
| --- | --- | --- | --- |
|A→B service 8000 |A:45000→B:8000 |MAC-A→MAC-B |No routed hop |
|B→A reply |B:8000→A:45000 |MAC-B→MAC-A |No routed hop |

A wrong VLAN or disconnected link invalidates this declared shared-link premise even if arithmetic prefixes match. A neighbor entry is local reachability information, not proof the service listener, caller authorization or body is correct.

### B-03 — Longest prefix, then comparable alternatives

Selected table contains 198.51.100.0/24 via R1 metric 10 and 198.51.100.16/28 via R2 metric 100. Destination .20 matches both, because /28 covers 16–31. /28 is longer, so choose R2 despite the larger metric. Destination .40 is outside /28, so choose R1.

| Destination | Matching prefixes | Selected next hop | Reply requirement |
| --- | --- | --- | --- |
|.20 |/24 and /28 |R2 |Destination's independently selected reverse route |
|.40 |/24 only |R1 |Same independent ownership requirement |

Do not change a lower metric to “repair” a deliberately more-specific route until the actual selected table/prefix is known. Route-get observation is a lookup at stated inputs; it is not a packet delivery receipt.

### B-04 — The missing-reply control with source validation fixed

Return to B-01, then remove S's default and ensure no alternate/default/policy-selected route to A exists. In the separately released offline guest, explicitly set/read S all and actual-ingress rp_filter 0; effective `max(all, ingress)=0`. Preserve R forwarding-enable-before-final-settings order and otherwise allowed listener/policy. This prevents strict/loose reverse-source validation from replacing the intended missing-reply mechanism with a pre-TCP drop.

| Claim stage | Predicted result / needed evidence |
| --- | --- |
|S-link SYN ingress |Can be captured under the declared forward route; names a link observation |
|TCP matching |Expected for S:8080 with validation 0/listener/policy; link capture alone cannot prove it |
|SYN-ACK return |Fails S's route to A; do not invent an emitted reply |
|Handshake / HTTP |No complete handshake, no accepted HTTP request/body |

A router's good route to S cannot create a return route in S. Before each missing-reply and paired repair phase, read the endpoint settings, rules/all route tables and original-source lookup again. Record unavailable/contradictory predicates as an invalid control, not an expected timeout pass.

### B-05 — Neighbor unresolved is an earlier fault

In B-01 A has a valid default route but the R-left neighbor never answers the fixture's ARP exchange. The route selects left output; neighbor resolution cannot construct the required unicast frame. The model does not manufacture one universal timeout/error string.

| Evidence point | What can be seen | What cannot be inferred |
| --- | --- | --- |
|A link |ARP request for R-left under fixed capture scope |S listener or HTTP receipt |
|A route lookup |Gateway/interface selected |Gateway neighbor responds |
|R ingress |No request IP packet in this fixed failure |All real-world causes of absence |

Contrast B-04: there the SYN traverses R to S but cannot return. The discriminating observation is at an explicitly named boundary. A timeout at the original requester is compatible with both and does not localize either by itself.

### B-06 — IPv6 link-local gateway scope

Declare A 2001:db8:1::10 with an on-link /64 route on eth0 and default via 2001:db8::10%eth0. R has right prefix 2001:db8:2::/64; S 2001:db8:2::20 has an explicit default via R's right link-local address. IPv6 forwarding/policy/NDP are declared separately from IPv4.

| Owner | Final IPv6 endpoints | Neighbor selected | Scope |
| --- | --- | --- | --- |
|A output |A→S |2001:db8::10 |eth0, A link |
|R right |A→S |2001:db8:2::20 |R right link |
|S reply |S→A |R right link-local |S link |
|R left |S→A |2001:db8:1::10 |R left link |

If A also has eth1 with another 2001:db8::10 neighbor, the gateway text alone is ambiguous; the output interface completes identity. NDP is ICMPv6, not IPv4 ARP. Filtering every ICMPv6 message can remove neighbor discovery and packet-size error mechanisms, so allow only the explicitly required scopes/types rather than inventing a blanket success premise.

### B-07 — Local delivery and loopback ownership

Declare A's local route for 192.0.2.10 and loopback 127.0.0.0/8. A connects to its own 192.0.2.10:8000; route selection is local, so this model does not require ARP for an external gateway. A connect to 127.0.0.1 targets A's namespace. The same text from namespace S targets S.

| Request origin | Destination text | Local owner | Evidence to add |
| --- | --- | --- | --- |
|A |127.0.0.1:8000 |A socket namespace |A listener/handshake/body |
|S |127.0.0.1:8000 |S socket namespace |S listener/handshake/body |
|A |A 192.0.2.10:8000 |A local route |Bind/policy and application evidence |

Loopback is not a shortcut to whichever server the author intended. This ownership fact later explains two `localhost` occurrences in SSH-L and why a container's loopback bind is not a host publication target.

### B-08 — Policy table and hop budget

Declare an explicit rule: source 192.0.2.10 selects table 100; other sources select main. Table 100 defaults via R2; main includes a more-specific destination route via R1. For a packet from .10, the comparison belongs to table 100, so its default can select R2. Do not compare main's prefix as though all tables were one unordered bag.

Now give the chosen path initial TTL 2 with two forwarding routers. First router decrements to 1 and can forward. The next router would exhaust the hop budget and cannot deliver this ordinary forwarded packet; appropriate error generation/return policy is a separate condition. S is not reached simply because all prefixes match. For IPv6 the analogous budget is hop limit. This finite case omits ECMP, VRF and special policy actions; actual lookup needs the source/mark/interface inputs recorded.

### B-09 — Mark rule precedes source rule

A supplies source 192.0.2.10, destination 198.51.100.20 and mark1. Rule100 matches first and table 200 has a default through 192.0.2.3. The source rule would have selected table 100 via192.0.2.2, but is not consulted after a successful earlier lookup.

| Direction / owner | Lookup | Frame target / final IP peer |
| --- | --- | --- |
|A request |mark1→table 200→R3 |MAC-R3 /198.51.100.20 |
|R3 egress |Its own destination route |MAC-S /same final destination |
|S reply |S's independently declared route to A |Its return gateway /192.0.2.10 |
|Return router |Own route/neighbor to A |MAC-A /192.0.2.10 |

The reply is not guaranteed to carry the same mark or select the same gateway. Freeze both direction contexts. A generic route probe lacking mark1 can truthfully show a different table while being irrelevant to this packet.

### B-10 — Table miss continues; prohibition stops

Under mark1, table 200 has no route to the remote destination. Lookup continues to source rule 200; table 100 returns its default throughR2. Change only table 200's outcome to prohibit: lookup terminates there, without fallback to table 100/main. Neither condition is an unresolved ARP entry.

| Specialized result | Next action | Neighbor gate |
| --- | --- | --- |
|Miss |Continue later matching rule |Resolve selected later gateway |
|Prohibit |Terminal policy failure |No selected remote egress to resolve |
|Route viaR3 |Stop policy search |Resolve R3, which can still fail |

Predicted error behavior needs its exact tool/syscall/context; this source does not manufacture one universal message. A failed capture on the presumed R2 path is unavailable evidence, not proof a terminal prohibition occurred. Preserve the actual rule/table readback before attributing the requester symptom.

### B-11 — Same destination, different bound sources

Host A owns192.0.2.10 and192.0.2.11 in the declared namespace. Both target 198.51.100.20. Bound source .10 matches rule 200 and table 100 viaR2; bound source .11 does not and reaches main viaR1, if mark0. With mark1, the earlier mark rule can override both. Binding a source does not bind a destination gateway by itself.

The endpoints must have return routes to the actual source addresses. A response to.10 cannot repair a connection that used.11. If a diagnostic probes from.10 while the application selected.11, record the mismatch instead of treating the probe as proof. Name address family, source, destination, interface/mark/rule inputs and namespace in every retained lookup. Source-address automatic choice remains outside this fixed model.

### B-12 — TTL failure versus reply failure at distinct points

Give a request TTL1 and an off-link path with one router. A can resolve the gateway and emit a frame, but the router exhausts the forwarding budget before the endpoint. Give TTL2 for this one-router template: the endpoint can receive the request, subject to other gates. Remove only its reply route with effective source validation zero: now request delivery is possible but ordinary handshake cannot complete.

| Fixed failure | Earliest named boundary | Later stages not established |
| --- | --- | --- |
|TTL1 |Router forwarding budget |Endpoint SYN/TCP/body |
|Neighbor absent |A link next-hop resolution |Router IP ingress |
|Endpoint reply absent |Endpoint SYN-ACK lookup |Complete handshake/HTTP |

Appropriate TTL-error return is a separate path; an absent client error does not prove no router discarded a request. For IPv6 say hop limit rather than TTL and preserve ICMPv6 scope. The policy panel's one-router TTL contract must not be mistaken for arbitrary network topology discovery.


## Exercises

P1: in B-01 name both A's final IP destination and ARP target. P2: reverse every B-06 neighbor decision. D1: a capture on R-right shows a SYN but a report says “HTTP accepted”; repair the claim. D2: a route probe omitted the source under B-08; explain the ambiguity. G1: define the minimum missing-return control evidence. G2: design a neighbor-failure diagnostic without changing the everyday host.

## Complete solutions

**P1:** final IP destination 198.51.100.20; ARP target 192.0.2.1. MAC-R-left receives the frame while the IP packet targets S. **P2:** S resolves its right gateway, R resolves A on its left link; A's original request instead resolves its left gateway and R resolves S. Each cache belongs to its local namespace/interface.

**D1:** record “SYN bytes observed at R-right.” Add endpoint settings/policy/listener and scoped ingress evidence for a matching hypothesis, handshake evidence for transport and server/requester body evidence for HTTP. Missing SYN-ACK return means no handshake/accepted request. **D2:** table selection can differ by source; retain the original source/mark/interface rule inputs and compare the declared selected table, not whichever default a generic probe happened to use.

**G1:** freeze allowed forward path, endpoint listener/policy, all/actual-ingress rp_filter 0/effective maximum, endpoint rules/all tables/absent original-source lookup per phase, and link/counter scopes. Preserve failure and pair with a route restoration or scoped SNAT control; require actual handshake/body on the positive. **G2:** use a separately provisioned offline namespace/VM, fixed absent neighbor response, explicit capture readiness and bounded requester. Compare route selection, neighbor request and router ingress; do not infer absence from a failed capture process. Cleanup only acquired topology/processes.

## Additional route exercises and full solutions

**P3:** Source.10, mark1, table 200 miss, table 100 route: gateway? **Solution:** rule 100 lookup misses; rule 200 succeeds, selecting192.0.2.2. Main's different route is not compared after that success. The selected gateway still needs a neighbor.

**P4:** Destination192.0.2.10 equals A's own address, mark1: useR3? **Solution:** no; the declared local rule 0 delivers locally before mark lookup. A local socket/policy/body still matters, but no external ARP is needed in this model.

**D3:** Client timeout attributed to ARP despite a terminal prohibit rule. **Solution:** no remote egress was selected, so that diagnosis uses the wrong stage. Compare actual rule/table result, local error, capture availability and neighbor state. Do not create an ARP entry to bypass an owned policy contract.

**G3:** Design an asymmetric-route control. **Solution:** specify original source/mark, each selected forward table and next hop, endpoint reply lookup and independent reverse path. Decide whether source validation permits the asymmetry. For a missing-reply control retain all/actual-ingress/max 0 and per-phase route absence; for another policy test do not silently reuse that setting as a production recommendation.



## Trust, evidence and checkpoint

Kernel routing/neighbor state and policy enforce the actual path; address strings do not. The trusted computing base (TCB), the components whose correct behavior the argument depends on, includes the guest kernel, netlink tools, configured links, capture/parser and supervisor. CAP_NET_ADMIN is contextual network authority, not a right to mutate every host resource. Observation recipes belong to a later released guest; `ip route get`, `ip rule` and `ip neigh` outputs remain environment-dependent. Draw both directions, label namespace/interface/frame/IP endpoints, and separate lookup, link ingress, TCP matching, handshake and body before continuing.

Sources: [iproute2 route manual](https://man7.org/linux/man-pages/man8/ip-route.8.html), [NDP](https://www.rfc-editor.org/rfc/rfc4861), [Linux IP sysctls](https://docs.kernel.org/networking/ip-sysctl.html), carried S05–S08. The next-hop-route and ipv6-neighbor controls are inserted after all worked cases.
