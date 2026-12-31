# NET-I — Encapsulation, path MTU and capacity arithmetic

Source02 expanded candidate (2026-10-06; full Source01 prose retained). Read [routes](02_frames_neighbors_and_bidirectional_routes.md), [transport](03_sockets_tcp_udp_and_stream_contracts.md) and [topology](08_namespaces_links_vlans_and_container_paths.md). Continue to [diagnosis](10_diagnosis_and_reversible_repair.md). No VPN was configured or bandwidth benchmark measured.

## Goals, terms and mental model

An **L3 tunnel** carries an inner IP packet inside an outer path. An **L2 tunnel** carries a link-layer frame/domain over an outer path. An **application proxy** terminates/opens sockets and relays bytes. These are different objects with different addressing/ownership. Encryption is an additional chosen protocol mechanism; encapsulation alone does not authenticate a peer or authorize an inner route.

An **underlay** carries the outer packet; an **overlay** is the tunneled logical path. **MTU** is a maximum packet size at a named layer/interface/path. **Overhead** consumes some outer capacity for encapsulation headers/authentication/padding under a declared protocol. **Path MTU** concerns the limiting path, not only the sender's interface. **RTT** is round-trip delay. **Bandwidth-delay product (BDP)** estimates bytes in flight needed to fill a simplified path: byte rate times seconds. **Queueing** adds delay when offered work accumulates; it is not identical to propagation delay.

Read `1500B−60B=1440B` with the layer names: outer budget minus declared encapsulation overhead gives inner IP budget. Do not subtract an IPv4 header twice or combine bits/bytes without conversion. For these no-options hand examples, inner IPv4 header 20B and TCP 20B leave 1400B payload; IPv6 40 B plus TCP 20B leave 1380B. Actual extension headers/options/padding and implementations need a frozen packet-format contract. The **trusted computing base (TCB)** includes tunnel implementation/keys/configuration, kernel routes/policy, endpoint apps and measurement supervisor/parser; a route diagram does not verify those components.

## Translation practice

“SSH-L is a VPN IP tunnel”: its fixed TCP forwards relay bytes across independent sockets. “MTU 1500 means 1500 application bytes”: identify which headers/layer consume that budget. “Ping worked, so large inference output cannot have MTU trouble”: a small packet exercises a different size condition. “BDP is measured throughput”: it is a dimensional idealized calculation; actual congestion/receive window/loss/competing traffic/application effects remain.

## Window bounds and transfer accounting

A **window** limits in-flight bytes in the simplified model; a **rate** is bytes per second; a **transfer size** is total bytes. Window/RTT provides one ideal upper rate, not a guaranteed throughput. Choose minimum(link byte rate, window/RTT) under a fixed no-loss, continuously backlogged, nonoverlapping model. Transfer seconds=bytes/effective modeled byte rate. Add declared setup, queue and computation stages only when they do not overlap. A streamed/pipelined system can require a different decomposition.

The new control takes decimal Mbit/s, integer millisecond RTT, window bytes, transfer bytes and declared queue/compute milliseconds. It derives byte-rate ratios and an ideal lower elapsed bound; decimal Number rate/elapsed displays can round, while the explicitly retained integer transfer fraction is exact within the bounded products, with explanations of omitted congestion/slow start/retransmission/receiver/application behavior. No buffer is resized. IPv6 inner-link minimum1280 and any below-IP adaptation remain explicit domain qualifications in the separate tunnel-budget model.

## Worked cases

### I-01 — Inner and outer route owners

Declare inner client 10.30.0.2→server 10.40.0.2 carried by tunnel endpoints T1=192.0.2.10 and T2=198.51.100.20. T1 has inner route 10.40.0.0/24 into the tunnel and a separate underlay route to T2. T2 has delivery/return inner routes and an underlay route back T1.

| Boundary | Endpoint pair | Lookup owner | Meaning |
| --- | --- | --- | --- |
|Before encapsulation |10.30.0.2→10.40.0.2 |Inner sender/T1 |Logical destination |
|Outer path |192.0.2.10→198.51.100.20 |T1/underlay routers |Tunnel carrier |
|After decapsulation |10.30.0.2→10.40.0.2 |T2 |Inner delivery/policy |
|Reply |Inner reverse plus outer T2→T1 |Server/T2/underlay/T1 |Both independent return layers |

Working underlay reachability alone does not prove an inner route, peer authentication, allowed policy or service body. The tunnel carrier and inner application have separate identifiers and acceptance predicates.

### I-02 — L2 tunnel versus proxy ownership

For an L2 tunnel, the inner object can include Ethernet sender/recipient, broadcast/VLAN semantics and an IP packet. At decapsulation the declared remote link-domain decision applies. For SSH-L, the browser's frame/IP/TCP header is not the tunneled original packet; channel bytes are delivered to a separately initiated destination socket.

| Mechanism | Inner object | Destination-side decision |
| --- | --- | --- |
|L3 tunnel |IP packet |Inner route/local delivery |
|L2 tunnel |Ethernet frame in stated domain |Bridge/link processing and then endpoint IP |
|SSH fixed forward |Application byte stream |New destination TCP socket |

Choosing one changes trust/exposure: extending a link domain may carry discovery traffic; a fixed forward admits selected socket requests. Neither category alone supplies authentication or permission. Name the chosen implementation/peer policy before configuration.

### I-03 — Split and full route templates

Declare split inner route 10.40.0.0/24 through T1 tunnel; default stays through local gateway G. Destination 10.40.0.2 chooses the tunnel;203.0.113.2 chooses G. A full-route template instead places a selected default through the tunnel, while explicitly preserving an underlay route to T2 so the carrier does not recursively target itself.

| Destination | Split route | Full-route premise |
| --- | --- | --- |
|10.40.0.2 |Tunneled /24 |Tunneled |
|203.0.113.2 |Ordinary default G |Tunneled default under explicit policy |
|T2 outer address |Underlay G |Explicit underlay reachability retained |

These are route templates, not a specific VPN product recipe. DNS policy and application proxy settings are independent; changing a route default does not specify every resolver's transport or query owner.

### I-04 — Overlapping prefixes and policy inputs

Local and remote networks both claim 10.20.0.0/24. A destination 10.20.0.2 may select the locally connected route rather than the intended remote tunnel under the chosen table. The address text alone cannot say which host the user meant.

Design choices include renumbering, explicit separated routing contexts, selected policy routes or controlled translation, each with its own bidirectional/identity consequences. Do not add an arbitrary more-specific route and assume the reply/application identity becomes correct. Freeze source, table, interface and intended peer; capture inner/outer boundaries. Overlap is an addressing/route ambiguity, not automatically a cryptographic tunnel failure.

### I-05 — Derive a fixed encapsulation budget

Outer path budget 1500B; declared overhead 60B including all selected carrier costs. Inner IP budget 1500−60=1440B. For no-options IPv4 TCP, payload 1440−20−20=1400B. For no-extension IPv6 TCP, payload 1440−40−20=1380B.

| Layer | IPv4 example | IPv6 example |
| --- | --- | --- |
|Outer budget |1500 |1500 |
|Declared encapsulation |60 |60 |
|Inner IP budget |1440 |1440 |
|IP/TCP headers |20+20 |40+20 |
|Payload budget |1400 |1380 |

A negative budget is invalid input, not a zero-capacity success. This companion declares an unfragmented IPv6 link/tunnel without below-IP adaptation, so an inner budget below 1280 bytes is refused. RFC 8200 requires IPv6 links to carry at least 1280 bytes; a link unable to do so needs fragmentation and reassembly below IPv6. The refusal checks this declared domain, rather than claiming every encapsulation with such arithmetic is impossible. If TCP options add 12B under a new declared template, subtract 12 further. The 60B number is not a universal WireGuard/IPsec/VPN overhead or measured MTU; no chosen VPN implementation is claimed.

### I-06 — Small handshake, large transfer failure

Declare small handshake packets fit a bottleneck but a later inner packet exceeds its capacity. IPv4 with DF prevents ordinary router fragmentation and needs appropriate fragmentation-needed feedback for PMTU handling; IPv6 routers do not fragment forwarded packets and use Packet Too Big feedback. Blocking the required error path can cause size-dependent stalls under the selected implementation.

| Observation | Established | Still open |
| --- | --- | --- |
|Ordinary handshake complete |Small transport path worked |Large-size/error/application behavior |
|Large packets/retransmissions plus missing PTB |Size-dependent hypothesis |Exact bottleneck/drop cause unless scoped evidence proves it |
|Corrected owned MTU/error-path then exact body |This controlled response |General bandwidth/VPN reliability |

A stalled inference response could also reflect application framing, backpressure or computation. Compare packet sizes, error/counter boundaries and app timing before calling it an MTU fault. Do not rewrite production MTU from one hand example.

### I-07 — BDP with units

Hand rate 100Mbit/s is 100,000,000bit/s, not 100megabytes/s. Divide by 8 to get 12,500,000B/s. RTT 40ms=0.040s. Product 12,500,000×0.040=500,000B, about 488.28125KiB because 1KiB=1024B.

If available in-flight ceiling is only 100,000B, a simplified no-loss upper rate iswindow/RTT=100,000/0.040=2,500,000B/s=20Mbit/s, below the declared 100Mbit/s pipe. This ignores protocol details, pacing/loss and application limits; it diagnoses one capacity constraint, not a promised improvement from setting a buffer. State the measurement interval and actual bytes before a throughput claim.

### I-08 — Queueing and end-to-end latency

Declare pure transmission of 1,000,000B at 10,000,000B/s takes 0.1s. Add fixed modeled propagation/setup 0.04s, queue wait 0.03s and application work 0.20s, yielding 0.37s under this nonoverlapping decomposition. If pipelining overlaps stages, simply summing durations is no longer the same model.

An inference service has token-generation/queue/batching/application work in addition to networking. The actual Transformer notebooks teach computation; they do not measure this serving decomposition. A VPN benchmark requires fixed payload, topology, workload, concurrency, warmup, timestamps and independent acceptance. Observe each stage rather than attributing every slow request to RTT or a firewall.

### I-09 — A receiver window can limit a fast link

Link100Mbit/s gives 12,500,000B/s. RTT40ms is 0.040s. Window100,000B allows an ideal2,500,000B/s, or20Mbit/s, so the minimum is 2,500,000. A5,000,000-byte transfer needs at least2 modeled seconds; with declared setup40ms, queue30ms and compute200ms, nonoverlapping total is 2.27s.

| Constraint | Derivation | Bound |
| --- | --- | --- |
|Link |100×10^6/8 |12,500,000B/s |
|Window |100000/0.040 |2,500,000B/s |
|Transfer |5000000/2500000 |2s |
|Declared extra stages |.04+.03+.20 |Total2.27s |

These are ideal arithmetic bounds, not observed throughput or a production tuning prescription. A large window can remove this modeled bottleneck while congestion/app limits still dominate in reality.

### I-10 — Adequate window and honest rate units

At200Mbit/s and25ms, BDP625,000B. Window1,000,000B yields40,000,000B/s, above link25,000,000B/s; link is limiting. Transfer5,000,000B has ideal0.2s transmission. A decimal megabit is 10^6bits; a mebibyte is 2^20bytes. Mixing Mb and MiB can introduce a factor8 and a binary/decimal difference.

The return path must carry acknowledgments/control/error traffic under the actual transport. A unidirectional bit-rate label cannot establish the full reverse route/window feedback. Preserve both direction sizes/timestamps and payload/schema if later measuring serving. Network budget, model tokens and serialized body bytes are distinct quantities.

### I-11 — Two nested encapsulation budgets

Declare outer path budget 1500B. Outer carrier X consumes60B in total, leaving1440B available for the next layer. Inside X, carrier Y consumes40B of that budget, leaving1400B for the innermost IP packet. These are two explicitly different named carrier costs; do not subtract either twice. No universal VPN overhead is asserted.

| Layer | Calculation | Remaining budget |
| --- | --- | ---: |
|Outer path |Given |1500B |
|After outer carrier X |1500−60 |1440B |
|After inner carrier Y |1440−40 |1400B inner IP |
|Innermost IPv4/TCP no options |1400−20−20 |1360B payload |
|Innermost IPv6/TCP no extensions |1400−40−20 |1340B payload |

IPv6 inner1400 meets the declared minimum1280. Change outer path to 1370 with the same costs: inner 1270 falls below that unfragmented/no-below-IP-adaptation domain and must be refused for IPv6. IPv4's arithmetic payload would instead be1230 under its stated header assumptions. Carrier route/peer trust, return path and feedback exist at their named layers, not merely in this subtraction. The tunnel-budget API accepts a total declared overhead; this case explains deriving that total100B from two costs, not an implemented nested protocol stack.

### I-12 — Five compute/transmit chunks and a critical path

Declare fixed setup+queue70ms, then five equal chunks. One sequential compute worker takes 20ms per chunk; one sequential transmission resource takes 8ms. Transmission can overlap computation of the **next** chunk, but each chunk must finish computing before its transmission starts. Resources are continuously available, no other overhead/loss/backpressure and exact body sizes are assumed.

| Chunk | Compute interval (ms) | Transmission interval (ms) |
| --- | --- | --- |
|1 |70–90 |90–98 |
|2 |90–110 |110–118 |
|3 |110–130 |130–138 |
|4 |130–150 |150–158 |
|5 |150–170 |170–178 |

Each send starts at max(its compute finish, previous send finish). Compute is slower here, so all final transmissions finish178ms after origin. Fully serialized nonoverlap would take70+5×(20+8)=210ms. Difference32ms follows these declared scheduling premises; it is not measured serving latency or a benchmark improvement. windowBound calculates only its nonoverlapping rate/window/extra-stage subset, not this pipeline scheduler. Real token batching, queues and ACK/congestion behavior could change the timeline, and partial output still requires final framing/correlation acceptance.

## Exercises and complete solutions

**P1:** underlay 1400B, overhead 80B, no-options IPv6 TCP: payload? **Solution:** inner 1320B; subtract 40+20 to get 1260B. Name each layer. **P2:** 200Mbit/s and 25ms:BDP? **Solution:** 200,000,000/8=25,000,000B/s; ×0.025=625,000B. This is an idealized amount in flight, not observed throughput.

**D1:** outer route works, inner route absent. **Solution:** carrier reachability alone cannot deliver the inner destination. Inspect decapsulating endpoint's inner route/policy and server reply, with separate inner/outer evidence. **D2:** handshake success used to dismiss MTU hypothesis. **Solution:** handshake packets may fit while large data fails; inspect sizes/PTB/DF/error paths and competing app-delay/backpressure explanations.

**G1:** design an overlapping-prefix remedy. **Solution:** first name intended namespace/peer and source/table selection. Prefer a coherent addressing/context design; if translation is chosen, derive both directions and identity change. Freeze policy/return paths and exact service body; no universal route shortcut. **G2:** design a truthful serving capacity report. **Solution:** separate request/body bytes, network timings, queue/work stages, selected transport/TLS and model computation. Preserve errors/unknowns and independent expected semantics. Link actual computation source and planned serving stage; do not turn this hand calculation into a benchmark receipt.

## Additional capacity exercises and full solutions

**P3:**100Mbit/s,50ms,window 250000B,transfer1000000B: ideal transmission bound? **Solution:**link12,500,000B/s; window 5,000,000B/s, so0.2s. Any separately declared nonoverlapping setup/queue/work adds afterward; no measured rate claim.

**P4:**IPv6 inner1280, TCP options12B: payload? **Solution:**1280−40−20−12=1208B. The minimum concerns the inner IP link budget, not1208 application bytes. Other extension/padding costs need their own contract.

**D3:** An overlapping compute/transmit pipeline uses a sum formula as exact latency. **Solution:**the nonoverlap assumption is false. Draw stage intervals and dependencies, derive a suitable overlap/critical-path model and retain actual timestamps before a measurement claim. Neither bound establishes a real benchmark.

**G3:** Design a VPN/serving performance report. **Solution:**freeze inner/outer routes/peer trust, MTU/headers/error policy, reverse ACK path, workload/concurrency/bytes and response semantics. Specify rate units, receiver/congestion constraints and queue/compute overlap; record actual source-bound outcomes/failures separately from these ideal calculations. No production buffer/MTU change follows automatically.


## Authority and checkpoint

VPN keys/peer/routes belong to explicitly authorized contexts. A new route or tunnel can change where sensitive application traffic goes, so configuration intent, effective state and actual allowed/denied/response paths need separate evidence. The tunnel-budget panel follows all cases. Derive two payload budgets and BDP by hand, trace both packet layers/replies and name one competing failure hypothesis. Carried S26/S29 and [IPv4 PMTU](https://www.rfc-editor.org/rfc/rfc1191) support protocol behavior. No software-specific VPN configuration or performance observation is supplied.
