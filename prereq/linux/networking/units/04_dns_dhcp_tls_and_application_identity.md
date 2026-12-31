# NET-D — Names, TLS identity and application success

Source02 expanded candidate (2026-10-06; full Source01 prose retained). Read [transport and framing](03_sockets_tcp_udp_and_stream_contracts.md) first, then [SSH forwarding](05_ssh_forwarding_and_connection_ownership.md). A name/address/status below is a declared fixture. No lookup, TLS handshake, API request or model inference was performed.

## Goals, mental model and prerequisites

An application commonly starts with a service name. A resolver obtains address candidates, a client selects a route/transport peer, TLS checks identity/trust where HTTPS is used, HTTP selects a resource/virtual host, and the body carries the operation's semantics. These are separate gates with separate evidence. You will explain who owns each gate, why a direct DNS tool can disagree with an application's name service, and why HTTP 200 can coexist with a failed model/tool task.

A **recursive resolver** pursues/caches answers for a caller. An **authoritative server** supplies data for its delegated zone. An **A** record supplies an IPv4 address; **AAAA** supplies IPv6. A DNS name need not have both. A **TTL** is a cache lifetime input, not a route lifetime or promise a running application reconnects immediately when it expires. A negative result can be cached too. The Linux application path may use hosts files and NSS services in configured order; a DNS-only utility does not automatically exercise that same path.

Read `app.lab.test → 192.0.2.20` as “this named resolver fixture returns this address,” not a statement about the public DNS. A short name such as `app` can involve configured search domains. Use an explicit full name and resolver context when reproducing a lookup. DNS can use UDP and TCP; blocking TCP because the first tiny response used UDP is not a complete DNS transport design. Encrypted DNS/browser caches/proxy settings require their own concrete application configuration and are not simulated here.

## Identity, routing and semantics

TLS **trust-chain validation** checks an authenticated path to an explicitly trusted issuer under the selected client policy. **Reference identity** is the service name/IP the client intended to authenticate; the certificate's presented identity must match it under the selected rules. **SNI** communicates a server-name choice in TLS; HTTP **Host** or the corresponding authority identifies the intended application resource host. These fields serve different layers and must be coordinated when a tunnel changes the socket endpoint.

Encryption without validating the intended peer does not establish authenticated confidentiality to that peer. A trusted certificate for app.lab.test does not become an IP certificate merely because an SSH tunnel listens at 127.0.0.1. A local fixture CA is a controlled issuer/trust anchor, not a reason to disable verification. Its keys/files need bounded ownership and must not become global host trust state.

The inference-serving stage in the [main roadmap](../../../COURSE_MAP.md) remains to be developed. Existing [Transformer reconstruction](../../../documents/03_transformer/notebooks/README.md) teaches computation; it does not establish an HTTP inference daemon. Existing [harness transport](../../../harness/lessons/004_real_models_tool_calls_and_transport.md) and its observed report (not included in public edition) provide the actual, narrowly bounded adapter evidence. These units use model-serving examples to connect interfaces without inventing a delivered endpoint or benchmark.

## Translation practice with solutions

“dig succeeded, so my application resolves”: a direct DNS query and configured hosts/NSS/application cache path can differ. “TCP connected, so TLS identity is correct”: connect only establishes transport. “Certificate trusted, so model output is true”: authenticated transport does not validate inference/task semantics. “A timeout proves no remote work”: cancellation at the caller does not prove the remote operation never started or stopped; effectful retries require owner-side idempotency reasoning.

## Configuration ownership across DNS, DHCP and HTTP

**DHCP** leases/configures addresses and related network inputs under a selected client/server authority. It does not authenticate an arbitrary application result or prove that every application uses the supplied DNS server. Distinguish offered, acknowledged/leased, applied effective interface/routes/resolver state and the application's selected peer. A DHCP administration project requires its own contained server/client protocol; no DHCP message is produced by these controls.

For a fixed cache timeline, an answer learned at t₀ with TTL T is usable under the declared model while t−t₀<T; at equality it expires. Positive and negative caches have independently declared intervals. A hosts-first resolver can bypass that DNS cache; a DNS-only caller cannot borrow a hosts mapping. A pooled established connection can retain its original peer independently of later name lookups. The resolver panel combines these explicitly selected paths and returns a peer **candidate**, never a TLS or application success verdict.

HTTP/1.1 framing is another grammar: a valid selected Content-Length counts message-body octets, while transfer coding uses its own framing. Contradictory or invalid length/transfer framing cannot be repaired by reading until an arbitrary timeout. This source teaches selected complete/malformed cases rather than implementing a general HTTP parser. TLS reference identity/SNI, HTTP authority/resource, response status and request correlation are independent gates even when a proxy selects the socket peer. A health resource can succeed while a different backend/resource or inference schema fails.

## Worked cases

### D-01 — Hosts/NSS versus direct DNS

Declare C's application resolution order includes its isolated hosts mapping `app.lab.test=192.0.2.20`, while a declared DNS-only query has no such record. The application can obtain .20 through hosts while the DNS-only utility reports no DNS answer. No contradiction exists: they inspected different sources.

| Caller | Input owner | Declared answer | Next evidence |
| --- | --- | --- | --- |
|Application getaddrinfo path |C hosts/NSS configuration |192.0.2.20 |Actual selected address/family, route/connect |
|Direct DNS tool |Chosen recursive/authoritative DNS path |No record in fixture |Query server/type/result and cache state |

Do not repair by editing a global resolver or hosts file. A future lab gives each process/namespace an independently owned mapping and retains exact configuration/readiness. Failure of one resolver path is not proof all name service is absent.

### D-02 — A works, AAAA has no route

Declare resolver candidates AAAA 2001:db8::20 and A 192.0.2.20. C has a working IPv4 route but no IPv6 route. A client selecting the IPv6 candidate first can fail or later try another address under its own algorithm. The source does not prescribe every client's ordering/fallback timings.

| Gate | IPv6 candidate | IPv4 candidate |
| --- | --- | --- |
|Resolution |Address supplied |Address supplied |
|Local route |Absent in declared C table |Present |
|Connection |No success from the absent route |Still needs neighbor/policy/listener/reply |

Record selected family/address and per-candidate errors. “The hostname failed” is too coarse; the same name can lead to distinct paths. Do not delete an AAAA record from an unrelated authority based on one caller's incomplete route.

### D-03 — Search list changes the question

Declare short input `app`, search suffix dev.lab.test, and an explicit mapping app.dev.lab.test→192.0.2.30. Another requester with suffix prod.lab.test obtains 192.0.2.40 under its own fixture. Same visible short word, different complete lookup questions.

| Caller configuration | Intended full name | Result |
| --- | --- | --- |
|C development suffix |app.dev.lab.test |.30 |
|H production suffix |app.prod.lab.test |.40 |

A diagnostic must preserve the original name, expansion/configuration and actual chosen peer. In a fixed exercise use an explicit name; a search-list change can accidentally redirect a serving client while its source code still appears unchanged. Configuration is part of the request's meaning.

### D-04 — Positive and negative cache state

Hand-declare a positive cached answer at time 0 with TTL 60 seconds. At time 20 its remaining modeled lifetime is 40 seconds; changing authoritative data at time 20 does not rewrite this cache instantly. At time 61 the modeled cached answer is expired and a fresh lookup is needed. An application retaining a pool connection can still use its already-established peer without doing a new lookup.

For a separately declared negative cache interval 30 seconds, a missing name learned at time 0 can remain unavailable to that caching caller at time 10 even if the authority added a record at time 5. The actual negative TTL derives from the response/protocol;30 is a fixed hand input, not a universal default. Observe the caller's query/cache/pool behavior rather than inferring it from one changed zone file.

### D-05 — DNS transport is part of reachability

Declare a fixture where the initial UDP answer indicates truncation and the selected resolver retries the query over TCP. UDP 53 is allowed but the required TCP 53 path is denied. The complete lookup fails despite one visible UDP exchange.

| Phase | Endpoint/protocol | Required gate |
| --- | --- | --- |
|Initial query |C ephemeral UDP→resolver 53 |UDP request/reply |
|Required retry |C ephemeral TCP→resolver 53 |TCP handshake and DNS response framing |
|Application resolution |Resolver output→caller |Complete accepted answer, not partial bytes |

The lab must declare its resolver behavior before attributing this failure. DNS TCP length/framing differs from raw UDP datagrams. Capture a failed path only in a released owned topology; do not open real firewall ports from this teaching prediction.

### D-06 — Tunnel endpoint differs from TLS identity

Declare C's SSH-L listener 127.0.0.1:18443 relays to H's app.lab.test: 8443. The certificate is issued by the fixture CA for app.lab.test. If the client URL useshttps://127.0.0.1:18443 with ordinary IP identity checking, that certificate does not identify 127.0.0.1.

| Layer | Declared value | Responsibility |
| --- | --- | --- |
|Socket endpoint |C 127.0.0.1:18443 |Reach local SSH relay |
|TLS reference identity/SNI |app.lab.test |Authenticate intended remote app |
|HTTP authority/resource |app.lab.test and fixed resource |Select intended application contract |
|Trust anchor |Owned local fixture CA |Verify chosen issuer/chain policy |

A future client must explicitly preserve the reference identity while directing the socket through the relay, or use an appropriate fixture IP identity certificate. Disabling verification is not the repair. The SSH host's authentication and the application's TLS identity authenticate different participants.

### D-07 — HTTP status versus exact result

Declare serving request id 17 asks for a fixed response schema with id 17, status ok and result 42. HTTP 200 body `{"id":18,"status":"ok","result":42}` decodes as valid JSON but fails correlation. HTTP 503 has an application failure status even if its body is valid JSON. HTTP 200 with id 17 and wrong result 41 also fails the task's independent expected result.

| Evidence | Successful level | Unresolved level |
| --- | --- | --- |
|TCP handshake |Transport |TLS/HTTP/body/task |
|TLS intended identity |Authenticated service transport |Authorization/result correctness |
|HTTP 200 |That status-level outcome |Schema/correlation/meaning |
|Exact id/schema/result |This fixed response predicate |Population reliability/general model truth |

This connects directly to the harness's historical fixture answer failure: correct observed command bytes did not satisfy a shortened final answer. Retain the separate gates rather than overwriting a failure with a plausible answer.

### D-08 — Timeout, pool reuse and uncertain completion

A request's local inactivity deadline expires after some bytes were sent. The caller closes its socket. Neither that timeout nor a new DNS answer proves remote computation was canceled. An already-pooled TCP/TLS connection also continues to name its established peer; DNS edits concern later lookup/connect attempts.

For a pure inference request, a retry may repeat work/usage even when no durable application effect exists. For an effectful request, use a declared operation identity and owner-enforced deduplication/recovery semantics. The network cannot grant exactly-once effects. Record sent/received byte/status boundaries and unknown remote state; do not report unknown usage or completion as zero. In the future serving project, bound serialized bytes, response grammar and total supervised lifetime separately from a socket inactivity setting.

### D-09 — A complete resolver/cache timeline

Declare DNS cache learned 192.0.2.20 at t0 with TTL 60; authority changes to 192.0.2.30 at t20. DNS-only request at t59 uses.20 because age 59<60. At t60 the model expires it and asks the authority, selecting.30. A hosts-first caller with an owned.40 mapping selects.40 at both times. A preexisting pool connected to.20 can still use.20, even after the cache expires.

| Owner/path | t59 candidate | t60 candidate | Extra gate |
| --- | --- | --- | --- |
|DNS-only |.20 cached |.30 refreshed |Current route/TLS/body |
|Hosts-first with mapping |.40 |.40 |That mapping's provenance |
|Existing pool |.20 established peer |.20 established peer |Connection and app health |

A fresh DNS answer changes no already-created socket in this case. The model's deterministic expiration excludes prefetch/serve-stale/recursive-chain variations; real resolver evidence must freeze those features.

### D-10 — Negative caching and TCP retry

Declare a negative DNS cache entry at t10, interval 30, and authority adds a record at t25. At t39 the selected DNS-only caller still sees negative; at t40 it can refresh. If the required query path has UDP truncation followed by denied TCP53, refresh fails and no accepted answer candidate is obtained. Existing negative state and failed transport refresh are different causes.

A hosts-first mapping can bypass this chosen DNS path, but no mapping means it reaches the same negative/refresh rules. A diagnostic needs the application's lookup source, query type/server, cache timestamp and required transport stage. Do not label “no DNS record” when the tool itself could not complete the TCP retry. No real firewall repair or cache flush is authorized by this example.

### D-11 — DHCP intent does not establish applied state

A fixture offer names192.0.2.50/24, gateway192.0.2.1 and resolver192.0.2.53. The client record later says the lease was accepted, but effective interface still uses.40 and the application resolves through its own proxy. Diagnose three separate transitions: DHCP client/server agreement, effective kernel configuration and caller name/proxy selection.

| Claimed evidence | Established | Still required |
| --- | --- | --- |
|Offer fields |Proposed configuration |Accepted lease/client identity |
|Lease record |That client accepted under fixture |Effective address/routes/expiry |
|Application peer |Selected operation endpoint |Intended identity/resource/body |

A route to the offered subnet cannot prove the lease was applied. A public resolver lookup cannot inspect the proxy's selected resolution context. Preserve who controls each configuration and the original failed request before changing any owned setting in a later release.

### D-12 — Framing, proxy authority and health

Declare response Content-Length5 but body bytes `hello!` before a next message. A parser must consume exactly5 for this body; treating the sixth byte as part of it changes subsequent framing. Conversely, only `hel` followed by EOF is truncated. HTTP200 does not erase either protocol error. Do not mix this fixed length example with transfer-coded framing rules.

Now the proxied socket reaches192.0.2.20, TLS checksapp.lab.test, HTTP authorityapp.lab.test chooses/infer, and a separate/health returns200. The inference body has wrong request id. Transport/identity/health may all succeed while the operation fails correlation. The proxy's routing authority and trust are part of the TCB; an untrusted forwarded header does not authenticate the original caller. Record exact framing/status/body/schema and intended resource instead of collapsing them into “the endpoint works.”


### D-13 — DORA messages and client/server/relay owners

Declare an initially unconfigured client C, owned DHCP server S and an explicit broadcast-capable local fixture. **DORA** abbreviates Discover, Offer, Request, Acknowledge; it is a useful initial-allocation trace, not every DHCP renewal path. Client port 68 and server port 67 are UDP endpoints. Use one transaction/client identity and chosen broadcast delivery for this example; actual flags/address/relay rules can select different reply delivery.

| Message /client transition | Selected fixture direction | Meaning |
| --- | --- | --- |
|Discover, INIT→SELECTING |C0.0.0.0:68→255.255.255.255:67 |Seek offers on its link |
|Offer |S:67→client/broadcast:68 under selected flags |Proposed address/options; no applied lease yet |
|Request, SELECTING→REQUESTING |C:68→server-port 67 broadcast in initial selection |Identify chosen offer/server; other offers are not silently accepted |
|ACK, REQUESTING→BOUND |S:67→C:68 under selected delivery |Accepted lease/timers/configuration must still be applied/read back |

A relay is a separately authorized message-forwarding participant carrying link context (including giaddr in the selected BOOTP/DHCP format), not an ordinary L3 router magically forwarding every broadcast. Server delivery to the relay and relay delivery to client need their own address/port/scope trace. DHCP options can supply router/DNS/lease inputs under [RFC2132](https://www.rfc-editor.org/rfc/rfc2132); neither an offer nor an ACK proves TLS/application trust or effective kernel state. The resolver companion does not simulate DHCP packets.

### D-14 — Lease, renewal, rebinding and expiration

Declare a3600-second lease starts at t0, with explicitly selected T1=1800 and T2=3150. These chosen values equal common0.5/0.875 fractions, but a server may supply different valid timers and clients can have other protocol behaviors. At t1799 C is BOUND under the fixture. At t1800 it enters RENEWING, requesting extension from the leasing server; at t3150 without ACK it enters REBINDING and requests from available servers via the specified broadcast path. At t3600 without extension the lease expires: the client must stop using the expired address under this protocol contract, not keep claiming valid ownership.

| Declared time | State /request owner | Evidence not supplied by a timer calculation |
| --- | --- | --- |
|1799 |BOUND |Applied address/routes/resolver |
|1800 |RENEWING toward leasing server |Actual request/ACK and renewed timers |
|3150 |REBINDING, selected broadcast |Available server/relay response |
|3600 with no renewal |Expired, stop address use |Actual removal/recovery/readback |

[The DHCP specification](https://www.rfc-editor.org/rfc/rfc2131) distinguishes these state owners. The scalar arithmetic does not discover a live lease or prove a DNS client follows the supplied options. Record original/renewed lease identity, acceptance and effective configuration separately. No DHCP service/client/lease or host setting was created.


## Exercises with complete solutions

**P1:** hosts maps a name but DNS query lacks it. Is application resolution impossible? **Solution:** no; determine the actual application name-service order and source. The declared hosts/NSS path can return an address. Still validate the selected address/family and later layers.

**P2:** cache TTL 60, learned at t10; is it expired at t65? **Solution:** age 55 seconds leaves 5 in the simplified model; expiry is t70. A pool connection may outlive that cached record because it already has a peer.

**D1:** “TLS chain valid” appears with a wrong reference hostname. **Solution:** chain validation and intended service identity are separate. Require both under the client policy; correct the fixture certificate/name relationship, not disable checks.

**D2:** HTTP 200 result id 18 answers request id 17. **Solution:** transport/status succeeded but correlation failed. Preserve the actual body/id and reject it for that task even if the numerical result looks plausible.

**G1:** propose a local TLS fixture boundary. **Solution:** an offline guest owns its CA/key/certificate/trust file, numeric socket targets, intended DNS/IP identity, fixed resource and requester. No global trust-store mutation; include valid-chain/name positive, wrong-name negative, untrusted-issuer negative and exact body gate. Setup/readiness/cleanup and capabilities precede release.

**G2:** choose two observations separating DNS failure and serving delay. **Solution:** retain the resolver's actual complete candidate/error result and selected socket peer/connection stage. If resolution never produced a peer, no service delay is established. If handshake/TLS/request transmission succeeded, server request-id/timing and response bytes can investigate delay, while local timeout still leaves remote completion uncertain.

## Additional names/application exercises and full solutions

**P3:** Positive learned t10 TTL30, now t40, authority changed at t20: cache or refresh? **Solution:** age 30 equals TTL, so this model expires and refreshes. If that transport fails, report unavailable/failed refresh rather than assuming the new answer was obtained.

**P4:** Negative learned t0 TTL20, now t19, hosts-first mapping present: no candidate? **Solution:** the owned hosts path selects its mapping before this DNS cache. The DNS-only path remains negative. Name the caller's actual lookup path before interpreting a tool result.

**D3:** Health200 is used to accept an inference response with Content-Length8 but only 5 bytes before EOF. **Solution:** health is another resource; the inference framing is truncated. Preserve both facts and fail the complete response predicate. TLS identity and correct id/schema/body still require separate checks.

**G3:** Design DHCP-to-serving provenance. **Solution:** retain lease/client/server identity, interval, offered versus applied address/gateway/resolver, effective readbacks and actual application resolver/proxy/pool context. Freeze intended service identity/resource and exact request/result schema. Administrative lease authority grants no unrelated zone, trust-store or application authorization.



The resolver timeline has its own control here. Continue to [the socket/TLS/body gate mechanism](03_sockets_tcp_udp_and_stream_contracts.md#network-net-c-socket-layer) to compare name candidates with connection, identity and exact response. Neither mechanism supplies native evidence.

## Boundary and checkpoint

The resolver/zone owner controls names; the kernel controls socket paths; TLS/client trust configuration controls authenticated identity; the application controls authorization/body meaning. The trusted computing base (TCB), the components whose correct behavior the argument depends on, includes each component, config and evidence parser. Administrative permission for one zone or a local fixture CA is not authority over unrelated host DNS/trust/firewall. Explain two cases where DNS works but the operation fails and two where a DNS-only probe does not represent the application. Read [the new-source ledger](../guides/NEW_PRIMARY_CLAIMS.md) for dated new claims and retrieval limits; no desktop interaction or endpoint observation exists yet.
