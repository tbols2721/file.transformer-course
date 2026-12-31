# Disposable routing/NAT lab — specification, not executed evidence

Date: 2026-10-05. Future Root source and execution release required. No command in this packet provisions the topology or changes a route, sysctl, firewall or service. The first implementation must run entirely inside an explicitly allocated offline disposable Linux VM, through its retained console. If namespace operations are denied there, stop and report unavailable. Do not substitute mutations on `example-gpu-host`.

## Purpose, topology and authority

Study actual IP forwarding, per-namespace routing, neighbor state, nftables filter hooks, conntrack/NAT and response paths. Separate these from SSH/application relay. Both allowed and denied paths require evidence. This is a bounded fixed-topology study, not production firewall deployment, Internet routing, a container runtime install or hostile-code containment.

| Namespace | Addresses/interface roles | Listener/route contract |
| --- | --- | --- |
| C internal client | 10.10.0.2/24 on c0; lo up | Default via10.10.0.1; fixed requesters |
| R router | 10.10.0.1/24 on rC; 10.20.0.1/24 on rS; 198.51.100.1/24 on rE; lo up | Own connected routes, IPv4 forwarding and sole owned nftables tables; no external default/uplink |
| S backend | 10.20.0.2/24 on s0; lo up | HTTP fixture bound10.20.0.2:8000 returns `BACKEND\n`; default via10.20.0.1 for baseline DNAT case |
| E external test peer | 198.51.100.2/24 on e0; lo up | Test service198.51.100.2:9000 returns `EXTERNAL\n`; initial explicit return route10.10.0.0/24 via198.51.100.1; no Internet default |

Three veth pairs connect C–R, S–R and E–R. All ends belong to these namespaces; no pair connects guest initial namespace or host uplink to the topology. “External” means the other side of this router in the fixture, not public Internet. Documentation addresses are isolated lab numbers. Initially no bridge is needed; a bridge/VLAN extension stays a separate phase inside the same specification.

Guest root is the provisioner; it needs namespace/mount authority for the chosen lifecycle, CAP_NET_ADMIN in each networking context, and CAP_NET_RAW/tool-dependent authority for captures. Worker apps/requesters are the dedicated unprivileged guest account, explicitly bound to declared addresses. The kernel, iproute2/nftables/conntrack tools, fixture server/parser and supervisor are trusted. Network namespaces do not isolate filesystem/UID/PID privileges; the offline disposable VM is the outer environment boundary. No untrusted code enters this lab.

## Source/capability gate and ordered setup

1. Record guest image/console isolation, actual kernel/tool versions, CONFIG_NET_NS and selected netfilter/conntrack/NAT support. Versions/options are not assumed from the authoring host. Pin a modern kernel supporting the selected syntax; initial NAT uses `ip` family. No flowtable offload, extra managers or unknown base chains are permitted in the initial fixture.
2. Obtain a newly owned guest-only mode0700 run directory. Verify proposed namespace/link/table names absent; retain ownership on every successful acquisition. Refuse collisions. Use unique short interface names and no caller-supplied host device/path.
3. Create C/R/S/E and veth pairs; bring lo and links up; assign fixed addresses. Verify interface/namespace identities and connected routes before services. Do not move any physical device into a namespace.
4. Enable IPv4 forwarding **only in R** before applying final router settings, because documented ip_forward transitions can reset dependent settings. Read back forwarding and per-interface/all rp_filter/send_redirects values; record the chosen baseline. Leave forwarding disabled in endpoints. In the owned offline guest topology, explicitly set E's `net.ipv4.conf.all.rp_filter=0` and `net.ipv4.conf.e0.rp_filter=0`, and S's `net.ipv4.conf.all.rp_filter=0` and `net.ipv4.conf.s0.rp_filter=0`, using the registered actual ingress interface names if they differ from e0/s0. Read back both values in each endpoint and record effective `max(all, actual ingress)=0`. These fixed settings isolate the missing-reply-route mechanism in RN-04/RN-09; with strict or loose source validation the SYN could instead be discarded before TCP socket matching. Setting only the interface or assuming a distribution default is insufficient. This is an isolated fixture setting, not a host/router recommendation. Static routes make the initial return paths explicit. No IPv6 forwarding/NAT is presumed from IPv4 state.
5. Build the entire initial candidate ruleset file for R's newly owned tables and syntax-check it in R. Apply atomically within that context and read back effective tables/chains/rules/counters. Initial namespace firewall remains untouched; never use an unscoped `nft flush ruleset`. A syntax pass is not a behavioral pass.
6. Start fixed E/S applications with retained child/descriptor ownership and explicit readiness. Inspect actual bind/listener state in the corresponding namespace. Start bounded captures on both sides of R and at endpoints; retain handles/readiness and exact capture scope. Start a conntrack observation process only for R's fixture flows, with explicit state/capture permissions.
7. Execute the frozen finite phases and preserve each failure. Before phase transitions, finish/collect requesters and use new flows/source tuples. An old NAT binding can survive a rule change. Do not delete unrelated state; resetting only all state in a verified newly owned namespace may be specified, but fresh namespace recreation is easier to attribute.

Proposed **observation** recipes, after future setup in the guest:

```text
ip -n LAB_R address show
ip -n LAB_R route show table all
ip -n LAB_R route get 10.20.0.2 from 198.51.100.2 iif LAB_rE
ip -n LAB_S route get 198.51.100.2
ip -n LAB_E route get 10.10.0.2
ip netns exec LAB_E sysctl net.ipv4.conf.all.rp_filter net.ipv4.conf.e0.rp_filter
ip netns exec LAB_S sysctl net.ipv4.conf.all.rp_filter net.ipv4.conf.s0.rp_filter
ip netns exec LAB_R nft list ruleset
ip netns exec LAB_R conntrack -L
ip netns exec LAB_S ss -lnt
```

`LAB_*` names and e0/s0 are placeholders for registered owned namespace/interface names. Commands are not executed here. Record actual exit/stdout/stderr; privilege-denied `ss` process metadata is not absence of a listener. Link-layer capture establishes where bytes were observed, not automatically the exact logical hook state; combine route/policy counters and conntrack tuples. Before **each** RN-04/RN-05 phase, read E's all/actual-ingress rp_filter values and effective maximum, policy rules/all route tables and lookup to C10.10.0.2; confirm no return route, including alternate/default/policy-selected routes, while the translated RN-05 source R198.51.100.1 retains its connected return route. Before **each** RN-09/RN-10 phase, similarly read S's settings and rules/tables/lookup to E198.51.100.2; confirm no return route while the translated RN-10 source R10.20.0.1 retains its connected route. Record these predicates with every paired case, not merely at setup. If effective rp_filter is not zero or the intended route absence is not established, the missing-reply control is invalid and must not pass under that label.

## Declared filter and translation model

R has only the reviewed owned filter base chain(s) and NAT prerouting/postrouting chains for this initial study. The forwarding chain defaults to drop, admits only the fixed permitted new service flows and their tracked established responses, and records denied test paths through explicit counters. INPUT/OUTPUT policy for R's own local traffic is explained separately; an INPUT accept must not be substituted for forwarded backend permission. Explicit neighbor/ICMP mechanisms appropriate to the current family/topology are retained where required; “all ICMP denied” is not a default IPv6 design.

Baseline routed allowed new flow: C10.10.0.2→E198.51.100.2 TCP9000. A distinct E9001 service is an owned forbidden listener, so denied tests show real policy denial rather than merely a missing server. Baseline DNAT new flow: E→R198.51.100.1 TCP8080 maps to S10.20.0.2 TCP8000; admit only that declared translated backend flow. An E8081 request is denied by a specified local INPUT rule/counter or explicit reject policy at the correct local-delivery path; without DNAT, it would otherwise target R itself. Choose and freeze that denial mechanism rather than labeling every unforwarded port a FORWARD drop.

SNAT outbound phase: scoped C→E9000 traffic leaving rE gets source198.51.100.1 with tracked selected source port. Do not hardcode that the original port always survives. Masquerade is a separately labeled alternative choosing egress address; do not run both policies ambiguously for one flow.

DNAT+SNAT phase: only the admitted E→published8080→S8000 flow receives source10.20.0.1 on rS. This demonstrates source-identity change and connected return path after removing only S's owned default route. Do not authorize all subnet-to-subnet traffic as a shortcut. The response still must traverse R's tracked inverse mappings and match the original client's endpoint.

## Finite expected cases, actual fields initially unavailable

| Case | Controlled condition | Expected path and acceptance |
| --- | --- | --- |
| RN-01 Routed positive | Forwarding/routes/filter baseline; C→E9000, E has explicit return route to C subnet | EXTERNAL exact response; unchanged endpoint tuple both directions; new L2 header on each routed link |
| RN-02 Forwarding negative | Disable only R forwarding in a fresh case | No accepted response; ingress request evidence and read-back disabled forwarding; do not fabricate one exact ICMP/error message |
| RN-03 Policy negative | C→owned E9001 listener, default FORWARD drop with dedicated counter | No accepted app response; drop counter plus ingress/not-egress evidence explains denial |
| RN-04 Missing return route | Remove only E's registered route to10.10.0.0/24, no SNAT; verify absent route to C and effective E rp_filter0 as above | SYN is predicted at E ingress. With the declared listener/policy and no other drop, TCP can match E9000; link capture alone does not prove that match. E cannot return SYN-ACK to C: no complete handshake, no accepted HTTP request and no EXTERNAL body. Endpoint route/settings readback and scoped captures discriminate this missing-reply mechanism |
| RN-05 SNAT positive | Same verified absent E return route and effective E rp_filter0; scoped source translation on R rE | Complete handshake and accepted HTTP request yield exact `EXTERNAL\n` response; E sees R198.51.100.1 selected port; inverse reply destination restores C tuple |
| RN-06 DNAT positive | E→R8080→S8000; S default viaR; no SNAT | BACKEND response; S sees E source; response source is restored to R8080 at E |
| RN-07 DNAT policy negative | Remove only corresponding FORWARD permit, retain mapping and S listener | Backend request withheld by routed filter; DNAT presence alone gives no acceptance |
| RN-08 Wrong hook negative | Substitute INPUT allow for the needed FORWARD allow in fresh case | Still no accepted DNAT backend response; demonstrate route-selected hook distinction |
| RN-09 Backend return negative | Keep DNAT; remove S default, no SNAT; verify absent route to E and effective S rp_filter0 as above | Translated SYN is predicted at S ingress. With the declared listener/policy and no other drop, TCP can match S8000; capture alone does not prove that match. S cannot return SYN-ACK to E: no complete handshake, no accepted HTTP request and no BACKEND body. Endpoint route/settings readback and captures localize the missing-reply mechanism |
| RN-10 DNAT+SNAT positive | Same verified absent S return route and effective S rp_filter0; add scoped source translation to R inside10.20.0.1 | Complete handshake and accepted HTTP request yield exact `BACKEND\n` response; both directions match worked-case transformations; S source observation explicitly changes |
| RN-11 Unpublished/local denied | E→R8081 with explicit local-denial counter | No accepted response; local INPUT path is observed; not mislabeled a forwarded/backend flow |
| RN-12 Existing versus fresh flow | Create one tracked connection, change owned DNAT selection for a second fixed backend, retain first only for this test | Old/fresh bindings attributed separately; no assumed migration; actual ports/tuple state captured |
| RN-13 Listener wrong bind | Owned S fixture temporarily listens only S127.0.0.1:8000 while DNAT targets S10.20.0.2 | No BACKEND response; correct policy/route can coexist with wrong socket bind; record target reset/refusal or actual endpoint behavior |
| RN-14 Cleanup/failure sensitivity | Inject supervisor failure after owned resources/one service acquired | Original failure preserved; no new admission; owned processes collected and resources released; leftover/cleanup error fails rather than silently passes |

RN-12 requires a deliberately taught persistent protocol and an additional owned backend endpoint before implementation; otherwise report it deferred, not covered by a one-request HTTP reconnect. Counters must be recorded at their correct hooks and per-case scope; NAT selection counters are not total connection-packet counts. Established filtering cannot serve as an application authorization check.

## IPv6 and topology extensions retained within the plan

After baseline acceptance, create a separate no-NAT IPv6 case on C/R/S/E with 2001:db8 prefixes, declared static connected/default routes, link-local next-hop/interface scope and explicitly required NDP/ICMPv6. Test allowed service, denied service, absent return route and omitted neighbor/PTB permission. Verify R IPv6 forwarding and any accept_ra behavior independently; do not infer this from IPv4. The IPv6 case is unavailable until new source/capability review and execution release.

For bridge/VLAN/hairpin transfer, a separate newly owned case can add a bridge in R's backend context and a registered H namespace at10.20.0.3. S/H same-domain test demonstrates bridged neighbor traffic; different explicit VLAN/PVID memberships deny that frame path without pretending a route fixes it. H→Routside8080 hairpin tests DNAT-only direct reply versus scoped SNAT-through-R reply. All new ports/links/table memberships and their positive/negative response predicates must be frozen first. No container daemon, Docker network or host VPN is used; their implementation paths are later lessons.

For MTU, later source review can specify one veth/tunnel MTU bottleneck and fixed payload thresholds, capture required ICMP/PTB and an application-controlled transfer. A declared overhead budget is not a measured VPN benchmark. Do not claim RN-01–14 cover this extension.

## Expected versus actual evidence and observed failure policy

Freeze case contract, request IDs/body bytes, timeout/size bounds, source hashes, guest versions/capabilities and exact topology before execution. Save configuration intent and effective read-back separately. Per case record input request; actual server-observed peer; source/destination/ports at each boundary; rule counters; original/reply conntrack tuple when applicable; requester stdout/stderr/status; exact accepted body or mismatch; capture/helper/application statuses; unavailable reason; completed cleanup. For RN-04/05/09/10 include the endpoint all/actual-ingress rp_filter values, effective maximum and original-source route absence from that phase. Distinguish (1) SYN bytes observed at a named link, (2) TCP socket matching, which link capture alone cannot establish, (3) completed TCP handshake and (4) accepted application request/exact body. In the missing-reply controls, do not label SYN ingress an HTTP request received, and do not invent an emitted SYN-ACK if route failure prevents transmission. The missing SYN-ACK return precludes the ordinary fixture handshake and HTTP acceptance. Raw pcap/logs stay linked, with sizes and hashes.

Before execution, all actual observation fields are absent/null. A successful ping or TCP SYN is not the required exact HTTP response. A denied path requires the specified mechanism and corroborating evidence; missing listener, unrelated DNS error or capture denial cannot pass a firewall-denial test. A source/capture stage that fails after emitting partial evidence must not produce an accepted record. Keep failed attempts and source revisions instead of replacing them with a green JSON.

Deadlines are supervisor policies using monotonic time, not hard real-time assurances. On any failure, stop admission, retain the first error and attach secondary cleanup failures. No rule edit outside the offline VM is authorized by this specification, even to investigate unavailable capability.

## Owned cleanup

Retain concrete resource identity/ownership at acquisition: namespace references/names, link endpoints, table names within R, files and child handles. Complete/terminate only registered requesters/captures/servers/monitors, signal through owned identities under the reviewed supervision design and collect all children. Release namespace descriptors and private mounts before removing associated owned named namespaces; removing an ip-netns name does not necessarily release a namespace still held by a process/reference.

Delete only owned nftables tables if retaining R temporarily; destroy only registered veth/bridge devices and names. Never issue an unscoped flush, broad process-text kill or deletion of guessed pre-existing resources. Read back absence of owned listeners, processes, links, namespace names/references and tables; preserve reports/captures and cleanup failures. Endpoint settings are discarded by destroying the whole owned topology, not restored by replaying a guessed host baseline. External supervisor/guest crash recovery destroys the disposable VM via its separately owned control path; shell traps cannot guarantee cleanup after SIGKILL or power loss.

## Remaining acceptance

Source/capability review, complete fixture implementation/API teaching, independent exact/predicate oracle, released native run and retained failures, independent native/report review, desktop companion and canonical source/navigation acceptance remain outstanding. Primary interfaces: [Linux forwarding/sysctls](https://docs.kernel.org/networking/ip-sysctl.html), [nftables project manual](https://netfilter.org/projects/nftables/manpage.html), [network namespaces](https://man7.org/linux/man-pages/man7/network_namespaces.7.html), [namespace lifecycle](https://man7.org/linux/man-pages/man8/ip-netns.8.html), [capabilities](https://man7.org/linux/man-pages/man7/capabilities.7.html) and [IPv6 NDP](https://www.rfc-editor.org/rfc/rfc4861).

## Development recipe and intended driver mapping

The historical approved planning body is preserved byte-for-byte in history/APPROVED_ROUTING_NAT_PROTOCOL.md.txt. In this prospective development copy only the recipe fence tags change from console to text, so a global Markdown example scanner cannot mistake an unreleased guest recipe for actual execution. After separate source and guest release, Central may allocate the intended laboratory Markdown path. Any future operational driver will be authored as .py.txt with an explicit intended .py mapping, full API teaching, fresh attempt ownership and frozen source/input hashes before execution. No operational driver, host/guest setup or lab result is supplied by these recipe texts.
