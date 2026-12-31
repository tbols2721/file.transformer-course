# Representative networking instruction and complete transfer solutions

Source02 dated provenance,2026-10-06: the entire approved2026-10-05 twelve worked cases and twenty-four complete transfer solutions is retained below. Documentation/hand predictions are not observed native results. The separate APPROVED_WORKED_CASES.md.txt raw copy preserves original bytes/links. This current companion adds only this visible context and adapts its source-ledger link to the actual current physical file plus labels the two historical recipe fences text for Source02 scope; Central records exact canonical href conversion/inverse later.

State: staged teaching source, 2026-10-05. Every observation below is a **declared prediction**, not captured output. No named address is a live target. The hand topologies have no Internet attachment. Actual MAC addresses, ephemeral ports, sequence numbers, timing and error text must be observed in a separately released lab. Primary support is indexed in [the source ledger](PRIMARY_SOURCES.md).

## Define the objects before following them

A **link** connects interfaces that can exchange the relevant local frames. An **interface** is an endpoint such as Ethernet eth0, loopback lo or a veth end. A **MAC address** identifies a link-layer endpoint in the declared Ethernet link; it is not an Internet route. An **IP address** identifies an addressed interface/host context for IP delivery. A **prefix** gives the leading bits shared by a range. A **route** selects local delivery or an egress/next hop under a policy. A **neighbor entry** supplies the next hop's link address where the link technology requires one.

A **packet** is an IP unit; an Ethernet **frame** carries one over a local link. A **port** is a transport identifier, interpreted with protocol/address/family context. A **socket** is a kernel communication endpoint accessed through descriptors; a TCP listener is a socket accepting new connections. An accepted socket is a different connection object. A **TCP tuple** here is `(protocol, source IP, source port, destination IP, destination port)` in a named namespace. The response reverses the endpoint pair, with any NAT mappings applied along its own path.

A **network namespace** owns networking state such as links, routes, sockets and firewall rules. Namespace loopback means that namespace's lo. A **proxy** terminates one transport connection and initiates another. A **forwarding router** passes IP packets between interfaces. **DNAT** changes destination fields; **SNAT** changes source fields. **Conntrack** records flow relationships used by stateful policy/NAT; its state label does not mean the application is correct. A **resolver** turns a service name into addresses under its own configuration. **TLS service identity** is the intended service name/address checked against authenticated certificate identity; address resolution alone cannot supply that identity.

Speak `192.0.2.77/26` as “address one ninety-two dot zero dot two dot seventy-seven, with twenty-six leading prefix bits.” Speak `A:45000 → B:8080` as “source socket at A port forty-five thousand to destination at B port eight thousand eighty.” A colon in an IPv6 address is not a port separator; use `[2001:db8::1]:8080` in an address-and-port display.

## Case 1 — Derive IPv4 /26 instead of counting dots

One octet has eight bits, with weights 128,64,32,16,8,4,2,1. IPv4 has 32 bits. A /26 prefix leaves `32−26=6` host bits, so the range contains `2^6=64` addresses. The last mask octet is `11000000₂=192`; the mask is 255.255.255.192.

For 192.0.2.77, the last octet is `01001101₂`. AND retains bits that are one in both operands:

```text
address: 01001101 = 77
mask:    11000000 = 192
AND:     01000000 = 64
host:    00001101 = 13
```

The prefix is 192.0.2.64/26. Its range is .64–.127 because the six remaining bits range 000000–111111. Under the ordinary IPv4 broadcast-subnet convention, .64 is the network identifier and .127 the broadcast address, leaving .65–.126, 62 host addresses. That subtraction is not a universal rule: /31 point-to-point links use their two addresses, and /32 describes one address/host route. IPv6 does not inherit this broadcast convention. [CIDR](https://www.rfc-editor.org/rfc/rfc4632) and [the /31 specification](https://www.rfc-editor.org/rfc/rfc3021) support the distinctions.

Predict membership before revealing it: .126 matches /26, .128 does not. Their masked last octets are respectively 64 and 128. A range calculation alone gives no permission to connect to any member.

## Case 2 — Cross an octet and split an IPv6 prefix

For 172.20.47.201/20, `32−20=12` bits vary and `2^12=4096` addresses exist. The third mask octet is `11110000₂=240`; the fourth is zero. Third octet 47 is `00101111₂`, which AND 240 becomes `00100000₂=32`. Thus network 172.20.32.0/20 spans 172.20.32.0–172.20.47.255. The third-octet stride is 16, not 20; the slash counts **bits**, not decimal values. 172.20.48.1 is outside.

IPv6 has 128 bits, conveniently displayed as eight hexadecimal groups of 16 bits. In 2001:db8:1234::/48 the first three groups are fixed. Allocating /64 children adds `64−48=16` subnet bits: the fourth group can be 0000 through ffff, yielding `2^16=65,536` distinct /64 prefixes. Child 2001:db8:1234:00ab::/64 is one of them, and has `2^(128−64)=2^64` address bit patterns. Counts describe address space, not a claim that every pattern should be assigned or that all address-configuration methods accept every prefix length.

Route/on-link configuration is a separate input. These arithmetic prefixes alone do not prove that a particular IPv6 destination is on-link. [NDP](https://www.rfc-editor.org/rfc/rfc4861) distinguishes prefix information for on-link determination from address configuration.

## Case 3 — Route to the next hop, retain the final destination

Declare A=192.0.2.10/24, router R left=192.0.2.1/24 and right=198.51.100.1/24, server S=198.51.100.20/24. A defaults via R left; S defaults via R right. R forwards and has both connected routes. TCP server S listens on 8080. Policy permits both directions; neighbors resolve successfully. No NAT.

```text
A / link-left / R:left — routing R — R:right / link-right / S
192.0.2.10     .2.1                   198.51.100.1         .100.20
```

| Step/owner | IP source:port → destination:port | Ethernet source → destination | Decision |
| --- | --- | --- | --- |
| A output | 192.0.2.10:45000 → 198.51.100.20:8080 | MAC-A → MAC-R-left | Destination is off A's connected /24; resolve the gateway .2.1 with ARP |
| R left ingress | Same endpoint tuple | Frame is addressed to MAC-R-left | R receives frame, examines IP destination and selects its right route |
| R right egress | Same endpoint tuple | MAC-R-right → MAC-S | Resolve S as an on-link next hop; decrement IPv4 TTL; no endpoint rewrite |
| S response | 198.51.100.20:8080 → 192.0.2.10:45000 | MAC-S → MAC-R-right | S needs a route to A; its default selects R |
| R left reply egress | Response tuple unchanged | MAC-R-left → MAC-A | Connected route to A and left neighbor |

ARP on A does not ask for S's MAC across the router. The IP destination remains S while the local frame destination is R. Routing constructs a new link header at each routed hop. [ARP](https://www.rfc-editor.org/rfc/rfc826.html) and [route lookup](https://man7.org/linux/man-pages/man8/ip-route.8.html) establish different interfaces.

For the missing-return-route variation, explicitly declare S's all and actual ingress-interface rp_filter values zero in the isolated offline fixture and read back effective `max(all, ingress)=0`, together with the absent route to A and absence of any alternate/default/policy-selected return route. Linux strict/loose source validation could otherwise discard an arriving SYN before TCP socket matching. With the stated listener, allowed endpoint policy and no other drop, the SYN can match S8080; a capture on S's link establishes SYN ingress alone. Deleting S's default then prevents a SYN-ACK return to A: no complete handshake and no accepted HTTP request/body, rather than an application receiving a request and failing to answer. Seeing one outbound packet is not a successful connection. A router's route to S cannot assign a route in S's own namespace. [Linux rp_filter semantics](https://docs.kernel.org/networking/ip-sysctl.html) supply the maximum rule; this is an isolated control, not advice to disable validation on a host.

## Case 4 — IPv6 default gateway and NDP scope

Declare A has 2001:db8:1::10/64 on eth0, an explicit on-link 2001:db8:1::/64 route and default via 2001:db8::10 **on eth0**. R has that link-local gateway on A's link and a right 2001:db8:2::/64 link. S=2001:db8:2::20 has a return default via R's right link-local address. R IPv6 forwarding and policy are explicitly configured for the lab. NDP/required ICMPv6 works. No NAT.

| Direction/owner | IPv6 endpoint pair | Next hop to resolve | Why |
| --- | --- | --- | --- |
| A request output | 2001:db8:1::10 → 2001:db8:2::20 | 2001:db8::10%eth0 | The remote prefix is not covered by A's on-link route; the interface identifies the link-local gateway scope |
| R right output | Same pair | 2001:db8:2::20 on right interface | Connected on-link route; NDP resolves the destination neighbor |
| S response output | 2001:db8:2::20 → 2001:db8:1::10 | R's right link-local gateway | S needs its own return route |
| R left reply | Response pair | A on left interface | Connected return route |

NDP uses ICMPv6 neighbor messages, not IPv4 ARP or broadcast address arithmetic. “Block all ICMPv6” can therefore destroy neighbor and error-path mechanisms. The lesson must teach the selected types and scope, not silently whitelist all traffic. IPv6 routers decrement hop limit and do not fragment packets as IPv4 routers may. [NDP](https://www.rfc-editor.org/rfc/rfc4861) and [IPv6](https://www.rfc-editor.org/rfc/rfc8200.html) provide the protocol basis.

## Case 5 — A listener, a connection and a valid answer differ

Declare namespace B has a service bound only to 127.0.0.1:8000. A is another host/namespace. B's external interface is 192.0.2.20. A connecting to 192.0.2.20:8000 does not reach that loopback-only listener. Connecting to A's own 127.0.0.1 targets A instead. A wildcard bind on B might make the service accept external addresses, but whether policy permits them remains another question. IPv6 wildcard acceptance of IPv4 depends on the declared family/V6ONLY settings; never infer it from one abbreviated `ss` row.

| Evidence | What it establishes | What remains open |
| --- | --- | --- |
| B ss shows LISTEN at 127.0.0.1:8000 | A listener in B's inspected network context | Reachability from A or correct application behavior |
| Capture shows SYN on B external link | SYN bytes arrived at that link observation point | Source validation, policy, TCP socket matching, handshake and application receipt |
| Capture shows SYN, SYN-ACK, ACK | Declared TCP handshake completed on that path | TLS identity and application response |
| TLS client accepts chain and intended hostname | The declared authentication checks succeeded | Required HTTP resource/body semantics |
| HTTP 200 with schema-valid expected marker | This particular response met the fixture contract | Every request, authorization scenario or future uptime |

If a certificate identifies app.lab.test but the URL is https://127.0.0.1, reaching the same bytes through a tunnel does not automatically make the certificate identify the IP address. Preserve the intended name/SNI and explicit trust policy in a future fixture, or issue the appropriate certificate; do not disable checking. [TLS service identity](https://www.rfc-editor.org/rfc/rfc9525.html) is distinct from [HTTP semantics](https://www.rfc-editor.org/rfc/rfc9110.html).

## Case 6 — SSH -L for a remote development server

Declare SSH client C=192.0.2.10 and SSH server H=192.0.2.20 on an isolated link. H's development app listens at H's 127.0.0.1:8000 and returns fixed body `REMOTE-DEV\n`. C's local forward listens on C's 127.0.0.1:18000. H permits that target. Here 22 is a symbolic SSH server port; the future disposable lab uses high port 2222.

Proposed recipe, requiring the owned topology/keys and reviewed config first:

```text
ssh -N -T -L 127.0.0.1:18000:127.0.0.1:8000 lab-user@192.0.2.20
```

| Independent connection | Request endpoint pair | Listener owner / connector | Response endpoint pair |
| --- | --- | --- | --- |
| Browser to local relay | C loopback:51000 → C loopback:18000 | C ssh listens; browser connects | C loopback:18000 → C loopback:51000 |
| Encrypted SSH transport | C 192.0.2.10:52000 → H 192.0.2.20:22 | H sshd listens; C ssh connects | H :22 → C :52000 |
| Destination application leg | H loopback:53000 → H loopback:8000 | H app listens; server-side SSH code connects | H loopback:8000 → H loopback:53000 |

Inside the SSH transport, channel bytes carry the application stream; the browser's original IP/TCP header is not DNATed into the third connection. H resolves a named fixed target when opening the destination leg; C separately resolves the SSH server name if one replaces its numeric address. Here numeric destinations require no DNS. Browser http://127.0.0.1:18000 refers to C; target 127.0.0.1:8000 refers to H. The body response traverses the same three connections in reverse byte direction. [OpenSSH forwarding options](https://man.openbsd.org/ssh.1) and [SSH channel protocol](https://www.rfc-editor.org/rfc/rfc4254) support this ownership model.

Kernel IP forwarding need not be enabled for this socket relay. Loopback binding narrows exposure to that network context; local peers may still access it. SSH authentication authorizes a tunnel under server policy, not every application operation reachable through it.

## Case 7 — SSH -R moves the listener, not the client process

Keep C/H, but C's application listens on C loopback:7000 and returns `CLIENT-APP\n`. C requests H loopback:17000 as a remote listener with a fixed target C loopback:7000. H's policy permits the listen request and forces loopback.

```text
ssh -N -T -R 127.0.0.1:17000:127.0.0.1:7000 lab-user@192.0.2.20
```

| Independent connection | Request endpoint pair | Owner and initiation |
| --- | --- | --- |
| H local requester to remote listener | H loopback:54000 → H loopback:17000 | H sshd-side listener; H requester connects |
| Existing SSH transport | C :52000 → H :22 | C initiated this transport; forwarding does not reverse login direction |
| Client-side destination leg | C loopback:55000 → C loopback:7000 | Client-side ssh opens the target connection in C |

The response starts at C's application, travels through the channel and arrives at H's requester. For a hostname fixed target, C performs destination resolution. “Remote” names the forwarding listener's side, not the side resolving every destination. Server PermitListen constrains the requested H listen endpoint; it is not a policy over arbitrary targets in C. Effective bind depends on GatewayPorts: no forces loopback, yes forces wildcard, clientspecified permits client selection. These values must be read back in the isolated daemon; a requested loopback string alone is insufficient when policy forces wildcard. [Server policy](https://man.openbsd.org/sshd_config.5).

## Case 8 — SSH -D and the SOCKS name decision

Declare C ssh listens on 127.0.0.1:1080 using -D. H can resolve app.lab.test to H loopback and reach its :8000 app. C's resolver deliberately has no such mapping. The SSH transport itself uses H's numeric address.

| Application request | Value in SOCKS destination | Destination lookup | Predicted outcome |
| --- | --- | --- | --- |
| Explicit proxy hostname mode | Domain app.lab.test, port8000 | Name is carried to the SSH far side H to connect | Can return REMOTE-DEV under the declared H mapping/policy |
| Explicit local-resolution mode | Application first attempts local resolution | C tries to obtain an address before issuing a numeric SOCKS request | Local name failure occurs before a useful forward request |
| Numeric request 127.0.0.1:8000 | Numeric address | No destination DNS lookup required | In this forward, H loopback is the target |

A future CLI comparison can use curl --socks5-hostname versus --socks5 with clean proxy settings. Browser proxy/DNS behavior must be specified and tested independently. SOCKS5's protocol includes more features than this OpenSSH study promises; the proposed forward exercises TCP CONNECT only and does not claim UDP ASSOCIATE support or DNS privacy for all browser traffic. [SOCKS5](https://www.rfc-editor.org/rfc/rfc1928) and [curl's actual interface](https://curl.se/docs/manpage.html).

## Case 9 — DNAT publishes a backend and requires its reply

Declare external client E=198.51.100.10, router R outside=198.51.100.1 and inside=10.20.0.1, server S=10.20.0.2. E connects to R:8080; DNAT maps it to S:8000. R forwards and allows that translated flow. S has default via 10.20.0.1. TCP source 45000 is illustrative. No SNAT.

| Stage | Source → destination | Route / policy / state |
| --- | --- | --- |
| E wire to R | 198.51.100.10:45000 → 198.51.100.1:8080 | E resolves its on-link R address |
| R after prerouting DNAT | 198.51.100.10:45000 → 10.20.0.2:8000 | Route lookup chooses inside; FORWARD policy must admit it |
| S ingress / TCP destination | Same translated tuple | Backend-bound packet retains E's original IP; with declared policy/listener it can match S8000. Link capture alone does not establish socket matching, handshake or HTTP receipt |
| S reply to R | 10.20.0.2:8000 → 198.51.100.10:45000 | S's default routes off-link reply through R |
| R reply after inverse mapping | 198.51.100.1:8080 → 198.51.100.10:45000 | Conntrack reverses original DNAT on response source |

The mapping's original direction is E:45000→R:8080; its reply direction as received at R is S:8000→E:45000. These tuples describe handshake packets as well as later application bytes; application receipt requires the handshake first. A rule granting INPUT to R:8080 does not replace FORWARD permission after DNAT selects S. A DNAT rule creates no backend listener. If S has no route to E, the missing-reply variation fixes/read-backs S all/actual-ingress rp_filter0 and verifies that no alternate/default/policy-selected route exists. This permits attribution to failed SYN-ACK return under the otherwise allowed listener/policy; link SYN ingress alone proves neither TCP matching nor HTTP receipt. No complete handshake or accepted HTTP request/body follows. If S instead bypasses R, the intended reply mapping cannot complete this declared path.

In the declared stateful path, NAT selection applies to a new flow and later packets use its tracked binding. Editing a NAT rule need not migrate an established connection; tests use fresh connections and distinguish existing entries. Rule-hit counters therefore must not be misread as counters for every translated packet. [nftables NAT and chain specification](https://netfilter.org/projects/nftables/manpage.html).

## Case 10 — Add SNAT and derive both inverse transformations

Same topology, but deliberately remove S's default route. E is not on S's 10.20.0.0/24 link. Before each no-SNAT/SNAT phase, read back S all/actual-ingress rp_filter0 (effective maximum0), its rules/all tables and the absent route to E; no alternate return route is allowed. Without SNAT, SYN ingress and predicted TCP matching under the allowed listener/policy do not complete a handshake because SYN-ACK cannot return; no HTTP request is accepted. To show the mechanism, add scoped SNAT for this DNAT flow to R inside address 10.20.0.1, whose connected return route is verified separately. With both-direction routes/policy and the mapped return path, predict a complete handshake, accepted HTTP request and the lab's exact `BACKEND\n` body; future actual evidence must establish all three. Declare translated source port 46000; real NAT may retain the original or select another port based on availability and policy.

| Stage | Source → destination | Consequence |
| --- | --- | --- |
| Original E request | E 198.51.100.10:45000 → R outside 198.51.100.1:8080 | Original tuple |
| After DNAT | E :45000 → S 10.20.0.2:8000 | Destination changed |
| After scoped SNAT | R inside 10.20.0.1:46000 → S :8000 | Server sees router source and can reply on its connected link |
| Reply entering R inside | S :8000 → R inside :46000 | Reply is addressed to tracked translated source |
| After inverse SNAT on reply destination | S :8000 → E :45000 | Return route lookup can target external E |
| After inverse DNAT on reply source | R outside :8080 → E :45000 | Client sees response from the endpoint it contacted |

The cost is changed server-visible client identity. SNAT is not a substitute for every route or policy: R still needs its route to E and forwarding permission; neighbor and link failures remain. Masquerade chooses an egress-interface address whereas this example chooses a fixed SNAT address. The selected mapping is maintained by state, not independently recomputed from the rule for every packet.

For hairpin variation, client C=10.20.0.3 and S share a LAN but C contacts R's outside address. DNAT alone makes S see C's local address, so S can reply directly to C from S:8000, bypassing R's inverse source rewrite. C expected R:8080. A deliberate SNAT-to-R-inside path forces S's reply back through R and restores the client-visible pair. This is a derived example with an explicit same-link topology; it is not a universal command recipe for all hairpin networks.

## Case 11 — Veth, bridge, VLAN and container address ownership

Declare namespaces App and Router. App eth0 is one end of a veth; its peer belongs to a Router-owned bridge. A second bridge port attaches Client. In an untagged single-domain fixture the bridge learns source MAC→port and forwards destination frames. If App and Client have same-prefix addresses and on-link routes, their traffic may be bridged directly; it does not require an IP FORWARD hop merely because the bridge resides in Router. IP forwarding applies when a declared L3 router actually routes between IP networks.

| Object | Owner/context | What it controls |
| --- | --- | --- |
| App 127.0.0.1:8000 listener | App network namespace | Reachable through App loopback; Router loopback is different |
| App eth0 and its connected route | App | L3 source selection/next-hop from App |
| Veth peer, bridge ports, VLAN membership | Router | Local frame path and tagged/untagged domain membership |
| Published router-address :8080 mapping | Router, if implemented there | May target App eth0:8000; cannot silently reach App's loopback-only listener |
| Return route to caller | App, then Router if routed | Required independently of publication |

With VLAN filtering enabled, assigning Client's untagged port PVID10 and App's untagged port PVID20 separates their declared broadcast domains unless additional routing/topology connects them. A wrong PVID can leave IP arithmetic correct but neighbor resolution failing. Namespaces scope networking state; they do not isolate all filesystem/process authority. [Namespace/veth interfaces](https://man7.org/linux/man-pages/man7/network_namespaces.7.html) and [bridge VLAN rules](https://docs.kernel.org/networking/bridge.html).

A future container lesson must inspect its selected runtime/gateway mode. Publication might use kernel translation, a user-space relay, direct routing or another configured implementation. Docker port-publishing documentation does not authorize installing a daemon or altering host firewall rules for this packet. Keep app bind, published endpoint, policy and source-address preservation as distinct facts.

## Case 12 — Diagnose an MTU failure without rewriting the firewall

Declare a tunnel with underlay IP MTU1500 and an explicitly measured/model-specified encapsulation cost of60 bytes. Inner packet budget is `1500−60=1440` bytes. With a 40-byte IPv6 header and 20-byte TCP header, no options/extensions, payload budget is `1440−40−20=1380` bytes. Actual options, extension headers, padding or VPN format can reduce it; the assumed60 is not universal VPN overhead.

A small handshake can fit while a larger transfer stalls. IPv6 routers require usable Packet Too Big feedback for PMTU handling; dropped feedback can hide the bottleneck. Examine source, tunnel ingress/egress and reply/error observations rather than declare every timeout a firewall drop. [IPv6 PMTU](https://www.rfc-editor.org/rfc/rfc8201).

| Symptom in owned fixture | Candidate explanation | Discriminating evidence | Narrow later repair and retest |
| --- | --- | --- | --- |
| Immediate refused connection | No listener or an active reject/reset | Same namespace ss; request/reply capture; explicit reject counters | Correct exact bind/service or selected policy, then verify response body |
| Timeout with SYN only at client | Route, neighbor, drop, reply loss, service delay | Route get, neighbor state, captures at successive boundaries, return route/policy | Change only demonstrated faulty owned state; test allowed and denied paths |
| SSH listener ready but forwarded curl fails | Target/DNS/connect failure after tunnel setup | SSH channel diagnostic; target-side lookup/listener; application leg capture | Fix target contract, not ExitOnForwardFailure setting |
| IP access works; hostname fails | Local/proxy DNS, NSS/search/cache, wrong address family | Resolver owner, query/address result, exact connect target | Repair owned mapping/configuration and retain intended TLS identity |
| SYN observed at server link; no completed handshake | Source validation/endpoint drop, missing return route or return policy; link arrival is not socket matching | Endpoint all/actual-ingress rp_filter maximum, rules/routes, listener and scoped captures; router reply counters. In the fixed missing-reply control, effective0 plus absent return route selects failed SYN-ACK return | Restore only the demonstrated owned return route/policy and retest handshake plus actual payload; no accepted HTTP request is inferred from SYN ingress |
| Handshake succeeds; large response stalls | MTU/PMTU, retransmission, app framing or backpressure | Packet sizes, PTB/ICMP, retransmissions, app read/write framing | Correct declared MTU/error path or application protocol after evidence |

## Prediction exercises with complete solutions

Attempt each question before opening its solution. These are staged hand-model exercises, not a certification or completed lab.

<details><summary>1. Derive 192.0.2.190/27 network, range and ordinary host interval.</summary><p>A /27 leaves five host bits, 32 addresses; mask last octet11100000=224. 190 is10111110; AND gives10100000=160. Prefix192.0.2.160/27 spans .160–.191; ordinary usable interval .161–.190 has30 addresses. The address190 is the last ordinary host here, not the broadcast.</p></details>

<details><summary>2. Split 192.0.2.64/26 into four equal children. Can .80/28 and .112/28 form one /27?</summary><p>Four children require two additional prefix bits: /28, stride16, at .64,.80,.96,.112. A /27 pair must be adjacent and aligned at a32-address boundary: .64+.80 form .64/27; .96+.112 form .96/27. The .80 and .112 children are separated by .96 and do not form one contiguous /27. Advertising a broader parent would include addresses not in the proposed pair.</p></details>

<details><summary>3. Why does 172.20.47.201/20 start at third octet32 rather than40?</summary><p>/20 fixes sixteen bits from the first two octets plus four high bits of the third. The third-octet low four bits vary, giving a stride of16. 47÷16 has quotient2 and remainder15; block start is2×16=32. Treating20 as a decimal stride ignores the bit prefix.</p></details>

<details><summary>4. How many /60 children fit in 2001:db8:1234::/48, and how many /64 children in one /60?</summary><p>The added subnet bits are12 and4 respectively, so2^12=4096 /60 children and2^4=16 /64 children per /60. Their product65536 agrees with the direct /48→/64 derivation. Do not subtract network/broadcast addresses from this IPv6 count.</p></details>

<details><summary>5. A's selected table has 198.51.100.0/24 via R1 and 198.51.100.16/28 via R2. Which covers .20? Does a lower metric on /24 override it?</summary><p>.20 is inside .16–.31, so the more-specific /28 selects R2 in the declared single-table ordinary route lookup. A lower metric on the less-specific /24 does not replace longest-prefix selection. Policy rules can first select a different table; source/mark/VRF and multipath cases need their own explicit context.</p></details>

<details><summary>6. Which address does A ARP for in case3? What happens if S lacks its return route?</summary><p>A resolves192.0.2.1, its on-link next hop, while its IP packet targets198.51.100.20. For the isolated missing-reply control, read back S all and actual-ingress rp_filter0 and effective maximum0, plus route absence to A in the relevant rules/tables. Otherwise source validation could discard the SYN before TCP socket matching. SYN link ingress does not establish a matched socket; with the stated listener/policy and no other drop, matching is predicted but SYN-ACK cannot return. Hence no complete handshake or accepted HTTP request/body. Inspect S's own settings/route and scoped captures, not just R's outbound route.</p></details>

<details><summary>7. Two interfaces each use a link-local gateway written 2001:db8::10. Why is that text insufficient to select one?</summary><p>Link-local identity has link scope. The same text can refer to different neighbors on different interfaces. A route must identify the intended output link, such as eth0. NDP then resolves the neighbor in that link context; there is no global MAC lookup for every 2001:db8::10.</p></details>

<details><summary>8. TCP handshake completes but the server returns HTTP503. Has the operation succeeded?</summary><p>Transport connection succeeded, but the declared successful-application contract did not if it requires200 and an expected body. Record the503 as application evidence. Conversely,200 alone can still contain the wrong or malformed body. Validate the response level specified by the task.</p></details>

<details><summary>9. A UDP send returns success. What additional result would establish the fixed echo lab's response?</summary><p>A matched application reply containing the declared request identifier and exact bytes, within the fixture policy, plus its observed endpoint tuple. Send success establishes local acceptance of a datagram operation, not remote receipt. A timeout does not uniquely prove where loss occurred. Do not reuse TCP handshake reasoning for UDP.</p></details>

<details><summary>10. Is connect-time DNS success sufficient to trust a TLS service?</summary><p>No. DNS supplies address candidates in the resolver's context; the TLS client must apply its trust-chain and intended service-identity checks. A tunnel changes the connection path without making a certificate for app.lab.test identify127.0.0.1. Preserve the reference identity and test both a valid and mismatched fixture.</p></details>

<details><summary>11. In case6, which two occurrences of127.0.0.1 refer to different hosts?</summary><p>The -L bind127.0.0.1:18000 belongs to C, where the browser connects. The target127.0.0.1:8000 is reached by server-side code in H. Both are loopback addresses in their own network contexts. A name “localhost” does not identify one universal endpoint across the SSH connection.</p></details>

<details><summary>12. In case7, who resolves a fixed target named client-app.lab.test, and who listens on17000?</summary><p>C's SSH client opens and resolves the fixed destination; H owns the remote forwarding listener. C still initiates the SSH transport to H. Remote listener placement does not make H initiate the fixed target connection in its own namespace.</p></details>

<details><summary>13. -D is up, but curl local-DNS mode cannot resolve app.lab.test while proxy-name mode succeeds. Explain.</summary><p>Local-DNS mode tries C's resolver before sending a numeric SOCKS destination. The declared C mapping is absent, so it fails before useful forwarding. Proxy-name mode sends the domain through SOCKS/SSH; H resolves it under the declared far-side mapping. Pin proxy settings and application behavior before attributing all DNS traffic to one side.</p></details>

<details><summary>14. ExitOnForwardFailure=yes reports no setup failure. Does this establish REMOTE-DEV is reachable?</summary><p>No. Successful bind/forward-request setup is distinct from each subsequent destination connection. A target can refuse, fail name resolution or return wrong content after setup. Require the exact application response and inspect the relevant destination leg.</p></details>

<details><summary>15. GatewayPorts=yes and -R127.0.0.1:17000 were requested. May the author assume effective loopback binding?</summary><p>No. The documented yes setting forces wildcard binding. Use a reviewed isolated-daemon policy appropriate to the required exposure, read back effective configuration and inspect the actual listener. The planned public-safe default is no; clientspecified is a separate scoped exposure exercise, not an everyday daemon change.</p></details>

<details><summary>16. DNAT maps R:8080→S:8000, but only an INPUT allow for8080 exists. What is missing?</summary><p>After prerouting changes the destination to S, routing sends the packet through the FORWARD path. The declared forwarding policy must permit that routed translated tuple. INPUT governs local delivery; it neither creates S's listener nor permits the router's forwarding path.</p></details>

<details><summary>17. Derive reply endpoints for case9 and explain why an arbitrary reverse-DNAT rule is unnecessary.</summary><p>In the routed baseline, S replies10.20.0.2:8000→198.51.100.10:45000 through R, including the SYN-ACK before application traffic. The tracked DNAT mapping rewrites the reply source to198.51.100.1:8080. State relates this response to the original flow; the fixture does not independently guess a reverse rule for every reply. With the return route removed, the isolated control verifies endpoint effective rp_filter0 and route absence each phase: SYN ingress alone is not socket matching or HTTP receipt, and missing SYN-ACK return prevents handshake/HTTP acceptance. State loss and untracked traffic need separate policy and evidence.</p></details>

<details><summary>18. In case10, which address does S see as its client, and what identity information has changed?</summary><p>S sees10.20.0.1 and the selected translated source port, not E's original198.51.100.10:45000. This enables a connected return path in the declared topology while losing network-layer client-source visibility at S. Application identity/authorization needs its own trustworthy channel; do not invent source identity from an untrusted header.</p></details>

<details><summary>19. A hairpin client and backend share one LAN. Why can DNAT-only break the client-visible response tuple?</summary><p>The backend sees the client's on-link source and replies directly from its own8000 endpoint. The reply bypasses R, so R cannot restore the published source endpoint8080 that the client contacted. Scoped SNAT makes the backend reply to R; inverse mappings then restore the expected client-visible pair. Other network designs can solve return routing differently; the same-LAN assumption matters.</p></details>

<details><summary>20. A NAT rule changes from backendS1 toS2 while one TCP connection remains open. Must that connection switch?</summary><p>No. Existing tracked flow bindings can retain S1. A new flow tests the new selection rule; preserve the old-flow observation instead of overwriting it. Record conntrack/tuple evidence and avoid treating one NAT rule counter as every translated packet count.</p></details>

<details><summary>21. Router publishes a port toward App eth0:8000, but App listens only on App127.0.0.1:8000. Is publication enough?</summary><p>No. App's loopback listener does not bind its eth0 destination. Correct the app's declared bind within the isolated fixture or choose an explicitly designed proxy in App's context. Router127.0.0.1 is also not App127.0.0.1. A publication mapping cannot erase socket/namespace ownership.</p></details>

<details><summary>22. Client/App have matching /24 addresses but untagged bridge ports in VLAN10/VLAN20. Why can neighbors fail?</summary><p>The IP prefix calculation assumes a link relationship that this VLAN topology does not provide. With filtering and stated PVIDs, frames inhabit different broadcast domains. Inspect bridge/VLAN membership and neighbor requests before changing IP routing or the firewall. Same address prefix does not force two ports into one Ethernet domain.</p></details>

<details><summary>23. Derive the no-option IPv4 TCP payload budget for case12. What does a handshake followed by large-transfer failure imply?</summary><p>1440 inner bytes−20 IPv4 header−20 TCP header=1400 payload bytes under the declared no-options/no-fragment assumptions. A successful small handshake only narrows the fault: later MTU/ICMP, flow control, framing or application failures remain. It does not prove the entire transfer path or uniquely identify a firewall.</p></details>

<details><summary>24. At100Mbit/s and40ms RTT, derive BDP. Does that alone predict measured application throughput?</summary><p>100,000,000 bits/s÷8=12,500,000 bytes/s; multiplying by0.040s yields500,000 bytes in flight to fill this idealized round-trip pipe. Actual throughput also depends on congestion/receive windows, loss, overhead, competing traffic and application work. This is a dimensional hand calculation, not a benchmark or a claim that setting one buffer produces100Mbit/s.</p></details>

## Checkpoint and evidence boundary

Without running commands, derive cases1–4 and list each case6–10 listener/connector/tuple in both directions. Explain why a route, NAT rule, listener, TCP handshake, authenticated TLS peer and schema-valid response are different claims. Choose one diagnostic case, state two competing hypotheses and an observation that separates them. Then read the relevant future lab specification and identify its privilege/ownership boundary before proposing any execution. Source correctness, native execution, independent review and desktop acceptance remain separate future gates.
