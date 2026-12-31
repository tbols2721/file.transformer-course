# NET-A — Address bits, prefixes and subnet reasoning

Source02 expanded candidate (2026-10-06; full Source01 prose retained), 2026-10-05. Addresses below are declared hand inputs. No packet, interface or address assignment was observed. This unit has no canonical lesson number. Continue to [frames and routes](02_frames_neighbors_and_bidirectional_routes.md); the [code-reading guide](../guides/CODE_READING.md) connects the exact arithmetic to the controls.

## Prerequisites and learning goals

Start with [Bash argument vectors](../../lessons/01_bash/001_shell_commands_and_argument_vectors.md): the string `192.0.2.77/26` is one argument, whose syntax must be validated before arithmetic. An integer is a count without a fractional part. A power `2^k` means multiplying two by itself k times; `2^0=1`. Integer division separates quotient and remainder: `77=1×64+13`. You will derive masks, ranges, membership, aligned children and address counts for both families, then explain why an address category supplies neither a route nor permission.

## Mental model and limits

An address is a fixed-width bit string, displayed for people in decimal or hexadecimal groups. A prefix is a constraint on its leading bits. Imagine a sorted address book: fixing the first p bits selects one contiguous block. Bits after p distinguish entries inside that block. This is arithmetic over labels; it does not show which entries exist, respond or belong to one physical link. IPv4 has 32 bits and IPv6 has 128; use exact integers, especially for IPv6. A JavaScript Number cannot represent every 128-bit integer.

Each IPv4 octet contains eight binary weights: 128,64,32,16,8,4,2,1. An octet is a byte-sized group, not a network boundary. Hexadecimal uses digits 0–9,a–f, each encoding four bits; `ab₁₆=10×16+11=171`. Eight IPv6 groups of four hex digits provide 8×16=128 bits. Leading zeros can be omitted; `::` represents enough zero groups to bring the total to eight and may occur only once. Address-plus-port notation uses brackets, `[2001:db8::1]:8000`, to avoid interpreting an address colon as a port separator. The companion accepts a documented pure-hex subset and rejects zone suffixes and IPv4-embedded notation; this parser limitation is not an IPv6 protocol limitation.

## Terminology and spoken notation

Read `a/p` as “address a with p leading prefix bits.” A **mask** has p ones followed by zeros. **AND** yields a one only when both input bits are one. The **network value** is `address AND mask`. The **host part** is the remaining varying bits. **Membership** means two addresses give the same network value under that mask. **Subnetting** adds fixed bits; **aggregation** removes fixed bits only when children completely cover one aligned parent. **Alignment** means the network value is a multiple of block size.

For width w, host-bit count is `h=w−p`; size is `s=2^h`; network is `n=floor(a/s)×s`; last value is `n+s−1`; offset is `a−n`. These equations also work at /0 and full width. In an ordinary IPv4 broadcast subnet with at least two host bits, first/last values have network/broadcast roles, leaving `s−2` conventional host values. A point-to-point /31 and a /32 host route need their own interpretation. IPv6 does not subtract an IPv4 broadcast address.

## Translation practice with solutions

1. “The slash is 26, so the last octet increases by 26.” Translate correctly: 26 leading bits are fixed; six vary; stride 64. The slash counts bits, not a decimal stride.
2. “These two hosts have /24 addresses, so they are on one Ethernet.” Correct: matching arithmetic prefixes alone do not establish an on-link route or common link. NET-B supplies those additional inputs.
3. “Private means encrypted.” Correct: private address allocation is a naming convention. Encryption, authorization, routing and listener binding are separate mechanisms.
4. “A /128 contains zero hosts after subtracting two.” Correct: size `2^0=1`; IPv6 has no IPv4 network/broadcast subtraction here.

## Allocation as a checked mathematical contract

A **requirement** counts intended endpoints, while a **block size** counts every address pattern reserved by a prefix. For an ordinary IPv4 broadcast subnet requesting r hosts, choose the least power of two s with s−2≥r, then prefix=32−log₂s. Here log₂s is the exponent needed to make s as a power of two; log₂64=6 because2^6=64. This is a stated addressing convention, not a promise the endpoints are authorized or active. **VLSM**, variable-length subnet masking, allocates different prefix lengths inside one parent. **Waste** here means conventional host capacity minus requested hosts; it does not mean the network/broadcast labels are faulty packets. The largest-first procedure reduces alignment gaps, but is an allocation heuristic rather than an optimal general packing theorem.

Maintain half-open integer intervals [start,end), where start is included and end excluded. A block of size s begins at a multiple of s; its last included address is end−1. Adjacent intervals can share an end/start boundary without overlap. Check alignment, containment and pairwise disjointness before reporting a valid allocation. An aggregate covers its complete interval, including any holes that were never assigned. Distinguish announcing a broader covering route from exact aggregation of owned children.

The allocation control supports an aligned /24 IPv4 parent and exactly three host requirements from 1 to 126, under the ordinary broadcast convention. It derives blocks, placement, gaps, host capacity and failure. The finite IPv6 variation allocates exactly three /64 children from an aligned /48; it never applies the IPv4 subtract-two rule. It refuses unsupported parents rather than guessing a production allocation policy. No addresses or routes are configured.

## Worked cases

### A-01 — Derive 192.0.2.77/26

Split 26 into 24+2: the first three octets are fixed and two high bits of the last are fixed. The last mask octet is 11000000₂=192; address 77 is 01001101₂. AND gives 01000000₂=64. Host bits 001101₂=13 give offset 13. With six host bits, size 64 and last 64+63=127.

| Quantity | Derivation | Result |
| --- | --- | --- |
| Mask | 24 full ones plus two high ones | 255.255.255.192 |
| Prefix | 77 AND 192=64 | 192.0.2.64/26 |
| Address interval |64 through 64+2^6−1 | .64–.127 |
| Ordinary host interval | Remove first/last conventional values | .65–.126,62 values |
| Membership |126 AND 192=64;128 AND 192=128 | .126 inside; .128 outside |

No claim of reachability follows. The control reveals exactly these bit operations before any route diagram.

### A-02 — Cross an octet: 172.20.47.201/20

Twenty fixed bits are 16 from two octets plus four high bits of the third. Third-octet mask 11110000₂=240. Forty-seven is 00101111₂, whose high four bits are 0010; AND gives 32. The fourth octet mask is zero, so 201 contributes only host offset. Twelve host bits give 4096 values. Offset is 15×256+201=4041; this is less than 4096.

| Item | Value |
| --- | --- |
| Prefix and mask |172.20.32.0/20;255.255.240.0 |
| First / last |172.20.32.0 /172.20.47.255 |
| Third-octet blocks |0–15,16–31,32–47,48–63 |
| Candidate 172.20.48.1 | Outside: 48 AND 240=48, not 32 |

The prefix is not 172.20.40.0; forty is not aligned to the 16-octet stride. A route covering /20 can include all 4096 labels, even when a deployment assigns only a few.

### A-03 — Four equal /28 children

Parent 192.0.2.64/26 has 64 values. The notation `log₂4=2` asks which exponent on two gives four: `2²=4`. Four children therefore require two additional fixed bits, giving /28 and child size 16. Let child index j run 0–3. Child start is 64+16j.

| j / added bits | Child | Range |
| --- | --- | --- |
|0 /00 |192.0.2.64/28 |64–79 |
|1 /01 |192.0.2.80/28 |80–95 |
|2 /10 |192.0.2.96/28 |96–111 |
|3 /11 |192.0.2.112/28 |112–127 |

The children are disjoint and their sizes sum 4×16=64. The .80 child and .112 child cannot form one /27: they are nonadjacent and omit .96–.111. The .64/.80 pair aggregates to .64/27; the .96/.112 pair to .96/27. A broader advertisement would introduce additional addresses and must not be presented as exact aggregation.

### A-04 — IPv6 /48 to /64

Write 2001:db8:1234::/48 in full as 2001:0db8:1234:0000:0000:0000:0000:0000. The first three 16-bit groups are fixed. A /64 child fixes the fourth group too, adding 16 subnet bits. Child count is 2^16=65,536, with child group 0000…ffff.

| Child | Fourth group / decimal index | Address pattern count |
| --- | --- | --- |
|2001:db8:1234::/64 |0000 /0 |2^64 |
|2001:db8:1234:ab::/64 |00ab /171 |2^64 |
|2001:db8:1234:ffff::/64 |ffff /65535 |2^64 |

All children together have 2^16×2^64=2^80 patterns, agreeing with 128−48=80. This multiplication is a consistency check, not an assignment plan. On-link determination and address-configuration rules need separate NET-B inputs.

### A-05 — Edges /0, /32, /128 and /31

At IPv4 /0, p=0, mask 0 and network 0.0.0.0; size 2^32=4,294,967,296 includes every IPv4 pattern. A /0 route is a default candidate, not a guarantee every destination works. At 192.0.2.77/32, h=0, size 1, first=last=.77; this host route selects one label. At IPv6 /128, the same equations select one 128-bit label.

For 192.0.2.10/31, stride 2 and range .10–.11. Under RFC3021's declared point-to-point use, both are endpoints; applying the ordinary broadcast-subnet `2−2` formula would falsely erase them. These contexts must be stated with the result. The browser's “ordinary /31” interpretation refuses to invent a conventional host interval; choosing point-to-point makes the two-endpoint rule explicit.

### A-06 — Parse and display are separate contracts

Input 2001:0DB8:0000:0000:0001:0000:0000:0001 expands to eight valid groups. For canonical pure-hex display, remove leading group zeros and lowercase hex. Two zero runs each have length 2; choose the leftmost longest run. Result 2001:db8::1:0:0:1. A single zero group is not compressed in this chosen canonical display rule.

Reject 2001::db8::1: two compression markers cannot independently say how many zeros to insert. Reject 192.0.2.256: an octet exceeds 255. Reject prefix 129 for IPv6 and a negative prefix. Do not turn a malformed address into a different address by modulo arithmetic or truncate a prefix. Parser refusal occurs before range arithmetic; the error is input evidence, not a network outage.

### A-07 — Categories are not access-control rules

Compare loopback 127.0.0.1 and ::1, private 10.0.0.0/8,172.16.0.0/12,192.168.0.0/16, shared 100.64.0.0/10, and documentation 192.0.2.0/24,198.51.100.0/24,203.0.113.0/24,2001:db8::/32. Shared carrier space is not an additional RFC1918 private block. Documentation space is for examples, not an intended public service endpoint.

| Statement | Necessary further mechanism |
| --- | --- |
| Address is private | Explicit link/routes, policy and response path for reachability |
| Socket binds loopback | Namespace/socket ownership and access policy for local peers |
| Payload is confidential | Authenticated encryption under a declared protocol/trust policy |
| Caller may infer | Application authentication, authorization and resource policy |

A private-address model-serving endpoint can be reachable by an unauthorized LAN peer if its bind/routes/policy permit it. Conversely, an address outside private ranges does not establish a publicly reachable service. Category labels are inputs to reasoning, not a complete security design.

### A-08 — Variable-size allocation with alignment

Allocate one /27 and two /28 blocks inside 192.0.2.128/26. The parent spans 128–191,64 values. /27 requires 32 and each /28 requires 16:32+16+16=64. Place the largest first at aligned .128/27, then .160/28 and .176/28.

| Allocation | Alignment check | Range |
| --- | --- | --- |
|.128/27 |128 remainder 32=0 |128–159 |
|.160/28 |160 remainder 16=0 |160–175 |
|.176/28 |176 remainder 16=0 |176–191 |

Trying to start the /27 at .144 fails alignment: 144 remainder 32=16; its true network would be .128 and overlap earlier space. Capacity counts alone are insufficient: interval ownership and alignment are invariants too. Keep an allocation table rather than inferring intent from unvalidated address strings.

### A-09 — Allocate 50, 20 and 10 hosts in one /24

Parent is 192.0.2.0/24. Fifty hosts require size 64 (/26), because 32−2<50≤64−2. Twenty require 32 (/27); ten require 16 (/28). Largest first places .0/26, .64/27 and .96/28. All starts are divisible by their sizes. Reserved count is 64+32+16=112; remaining interval .112–.255 has 144 patterns. Usable capacities are 62,30,14: waste 12+10+4=26 host slots.

| Requested | Block / inclusive interval | Capacity / unused capacity |
| ---: | --- | --- |
|50 |192.0.2.0/26, .0–.63 |62 /12 |
|20 |192.0.2.64/27, .64–.95 |30 /10 |
|10 |192.0.2.96/28, .96–.111 |14 /4 |

A reverse packet does not select a route because this ledger exists. The requester still needs an on-link/gateway decision and the endpoint needs its own return path. Allocated arithmetic space and operating packet paths remain separate evidence.

### A-10 — A small-first order creates an alignment hole

Use the same requirements but place ten first: .0/28 consumes [0,16). The twenty-host block needs alignment32, so it starts .32/27, leaving [16,32) unused. Fifty then starts .64/26, ending .128. Reserved count remains112, but the occupied envelope reaches128 because of the16-pattern gap. These are different quantities.

| Placement | Cursor before / aligned start | Gap |
| --- | --- | --- |
|10 hosts |0 /0 |0 |
|20 hosts |16 /32 |16 |
|50 hosts |64 /64 |0 |

A ledger that advances by the raw request count would instead propose overlapping or unaligned blocks. The corrected model advances by the reserved block size and rounds upward to a valid boundary. It reports gaps instead of quietly assigning them. A failed last placement retains earlier proposals but marks the overall allocation invalid; no partially configured network is implied.

### A-11 — Capacity failure and an aggregate hole

Three ordinary requirements of 126 each need three /25 blocks, each 128 patterns. A /24 has 256, so only two fit; the third start .256 is outside the parent. Even though requested hosts total378, the decisive contract is 384 reserved patterns exceeding256. No wrap to .0 is permitted.

Separately, .0/26 and .128/26 are disjoint but leave .64–.127 and .192–.255 unassigned. A /24 route covers both children and both holes; it is a covering advertisement, not their exact union. Request traffic to a hole may follow that aggregate and fail at a later owner. Reply reachability and policy cannot be inferred from a successful allocation of the two children. Keep aggregate ownership and any discard/local-delivery design explicit before advertising broader space.

### A-12 — IPv6 child indexing and scope are separate

Parent 2001:db8:1234::/48 fixes three 16-bit groups. Child index j from 0 through 65535 is the fourth group: index 171 is hexadecimal00ab, giving2001:db8:1234:ab::/64. Its size is 2^64; consecutive child starts differ by that exact integer, not by one last-octet increment. Three chosen children0,1,171 reserve3×2^64 patterns without an IPv4 broadcast subtraction.

A link-local address 2001:db8::10 additionally needs a zone/interface when the context has several links. This scope identity is not a /64 child allocation index. A public-looking or private-looking label alone supplies no route or security property. Read the address, prefix, scope/interface and service tuple aloud as four separate fields. The address parser's pure-hex subset refuses zone syntax; the route control supplies interface scope separately, an explicit implementation limit rather than a protocol prohibition.


## Prediction, debugging and design exercises

Attempt these before the complete solutions. P1: derive 192.0.2.190/27. P2: how many /60 children fit in 2001:db8:1234::/48, and /64 children in each? D1: an allocator proposes .80/27; locate the error. D2: a parser accepts 300 as an octet by wrapping; identify the contract breach. G1: reserve half of 203.0.113.0/24 and split the remaining half into four equal blocks. G2: design a service inventory field set that does not confuse private address with authorized access.

## Complete exercise solutions

**P1:** h=5, s=32, floor 190/32=5, n=160, last 191; prefix .160/27 and ordinary host values .161–.190. The address .190 is a host here. **P2:** added bits 12 and 4 respectively;2^12=4096 /60 children and 2^4=16 /64 children per /60; product 65536 matches direct /48→/64. No IPv6 broadcast subtraction applies.

**D1:** 80 remainder 32=16;.80 is not a /27 boundary. Masking it yields .64/27, range 64–95. If the author intended 80–111, no single aligned /27 represents that interval. **D2:** wrapping 300 to 44 creates a valid but unintended target. Reject outside 0–255 before construction; show the offending component and retain the original input.

**G1:** reserve .0/25, range 0–127. Remaining .128/25 has 128 values; add two bits to split into /27 children at 128,160,192,224, each 32 values. Their last values 159,191,223,255 exactly cover the remainder. **G2:** record family/address/prefix, namespace/interface, service bind/port/protocol, route/policy owner, authentication/authorization contract and evidence date/source. A “private=true” field is descriptive only; it cannot stand in for TLS verification or an allowed caller policy.

## Additional allocation exercises and complete solutions

**P3:** Allocate100,50,20 ordinary hosts largest first in192.0.2.0/24. **Solution:** sizes128,64,32; prefixes/25,/26,/27; starts.0,.128,.192; final end.224;32 patterns remain. Capacities126,62,30 give waste26+12+10=48. The envelope and reserved total are 224 because these starts have no gap.

**P4:** /48 child index 4096 expressed as the fourth IPv6 group? **Solution:** 4096=16³=0x1000, so2001:db8:1234:1000::/64. It is one of 65536 children, containing2^64 patterns. It says nothing about how many interfaces have addresses in that child.

**D3:** A ledger reports three /25 children inside a /24 as valid. **Solution:** each has 128 patterns, total384>256; the third start is outside. Report containment failure and retain the invalid proposal as evidence. Do not shorten the third block or wrap its address to conceal failure.

**G3:** Design allocation evidence for future serving networks. **Solution:** retain parent ownership, per-subnet required/capacity/reserved intervals, alignment and overlap checks, unused gaps, address-family/scope context and aggregate coverage. Then separately specify route/policy/bind/identity/reply/application owners. A successful arithmetic ledger supplies no TLS, authorization or response proof.



## Authority, evidence and checkpoint

The arithmetic's trusted components are the input validator and exact-integer operations. No privilege is required to reason by hand. Assigning addresses instead requires authority in a specific network namespace and affects delivery; this source grants none. Evidence for the browser is a declared-rule calculation. Actual interface/address state needs a released guest observation. Speak a prefix, derive its range, prove two memberships, reject one bad aggregation and explain one reachability limitation without controls. The address-prefix and subnet-allocation panels follow this complete worked section when integrated.

Primary support: [CIDR](https://www.rfc-editor.org/rfc/rfc4632), [/31](https://www.rfc-editor.org/rfc/rfc3021), [IPv6 canonical display](https://www.rfc-editor.org/rfc/rfc5952) and the carried primary ledger (not included in public edition). Desktop source and execution remain separate gates.
