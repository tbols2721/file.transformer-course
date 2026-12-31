# NET-H — Namespaces, veth links, bridges and VLAN ownership

Source02 expanded candidate (2026-10-06; full Source01 prose retained). Prerequisites: [packet policy](06_kernel_forwarding_and_nftables_policy.md) and [return translations](07_nat_conntrack_and_inverse_reply_paths.md). Continue to [encapsulation and capacity](09_tunnels_mtu_and_capacity.md). No namespace, container runtime or bridge was provisioned.

## Goals, objects and mental model

A network namespace provides a context for networking resources: interfaces, addresses/routes, sockets and network policy. A **veth pair** is two virtual Ethernet ends; traffic injected into one emerges at its peer. A **bridge** forwards frames between its ports using link-layer learning/policy. A **VLAN** identifies a declared link-layer domain; a **PVID** assigns untagged ingress to a configured VLAN in a VLAN-aware bridge. Routing connects IP networks under an L3 decision; bridging a frame is not automatically that routed decision.

Read `App:eth0 ↔ Router:vApp` as “one veth end belongs to App, its peer belongs to Router.” `Router:br0 ports(vApp,vClient)` names a bridge object and attached ends, not a universal default route. A **forwarding database (FDB)** maps learned source MAC/domain to bridge port under its configuration. Unknown/broadcast forwarding and learning are controlled by the selected bridge/VLAN settings; they are not a guarantee every frame arrives.

Network isolation does not isolate filesystem, process identity or every privilege. User, mount and PID namespaces control other resources and have their own authority/lifecycle semantics. Sharing one kernel means a container is not a VM boundary. The **trusted computing base (TCB)** is the set of relied-on components: guest kernel, provisioner, namespace/link/policy configuration, apps, evidence tools and supervisor. In the proposed lab an offline disposable VM is the outer boundary; no physical host device is moved and no guest uplink connects to the topology.

## Translation practice

“Router owns the bridge, so every bridge frame is routed”: bridge forwarding depends on frame/domain/port state; only a declared L3 routing hop uses the corresponding IP route. “Two namespaces both use 127.0.0.1, so their loopbacks collide”: each loopback belongs to its context. “Container publishes 8000, so app loopback 8000 is reachable”: locate the actual target interface/listener and runtime implementation first. “Namespace name removed, therefore namespace gone”: references/processes can retain it; name removal alone is not lifecycle completion.

## Reference and forwarding-database ownership

A namespace **name** is one way to retain/locate an object; a process membership or open reference can retain it too. The reference-lifetime model counts separately registered name, socket-descriptor references and member processes under a declared trusted fixture. Removing the name is not killing every process. Closing a listening descriptor does not close accepted sockets retained elsewhere. Cleanup must collect exactly owned identities and read back absence, preserving errors; the control sends no signals or namespace operation.

A bridge **forwarding database (FDB)** maps learned source MAC/VLAN context to an egress port. Known unicast can select an admitted destination port; unknown unicast can be flooded to eligible other ports under declared policy. VLAN membership/PVID affect that set. FDB entries are link forwarding state, not IP routes, application permission or proof a neighbor owns the expected TLS identity. A routed VLAN boundary additionally needs kernel routes, forwarding/filter and independent replies.

## Worked cases

### H-01 — Direct veth ownership

Declare App 10.20.0.2/24 on eth0 paired with Router vApp 10.20.0.1/24; each namespace has its ownlo up. App defaults via Router. App→an off-link service selects its gateway, resolves that link neighbor and sends through the veth. Router receives at vApp and makes its own route/policy decision.

| Object | Namespace owner | Relevant state |
| --- | --- | --- |
|eth0 |App |App address, neighbor cache, egress |
|vApp |Router |Router connected route, ingress policy |
|App lo /socket 8000 |App |Separate local namespace bind |
|Router lo /socket 8000 |Router |Different possible socket owner |

The pair links packet endpoints; it does not move App's socket into Router or copy Router routes into App. Captures name both interface and namespace. Application body success still needs the complete reverse path.

### H-02 — Bridge same-domain traffic

Declare Router br0 owns port vApp and vClient, both in one untagged VLAN-aware domain. App 10.20.0.2 and Client 10.20.0.3 have explicit on-link/24 routes. A learned FDB points MAC-App to vApp and MAC-Client to vClient.

| Direction | IP tuple | Frame path | L3 router hop |
| --- | --- | --- | --- |
|Client→App 8000 |Client 45000→App 8000 |Client end→vClient→br0→vApp→App end |None in declared path |
|App→Client reply |App 8000→Client 45000 |Reverse bridge ports |None |

Neighbors refer directly to the other host. The bridge does not rewrite source/destination to its own IP because the traffic is not addressed to an L3 router. Optional bridge/netfilter integrations need separate frozen kernel/configuration; this finite model does not assert that no firewall can ever inspect a bridge frame.

### H-03 — FDB learning and an unknown destination

Initially the declared bridge has no MAC-App entry. A permitted incoming frame from App allows learning its source→vApp in the relevant domain. A unicast toward an unknown destination follows the configured unknown-forwarding behavior; this example explicitly admits forwarding to eligible other ports. Once MAC-Client is learned, selected unicast uses vClient.

| State | Input | Declared bridge behavior |
| --- | --- | --- |
|No destination entry |Unknown unicast |Eligible-port forwarding in this template |
|Learned MAC-Client |Known unicast |Use recorded port in same domain |
|Wrong/stale entry |Same destination |Can choose a wrong port until state updates |

An FDB is not an IP route table and gives no application permission. Actual learning/aging/port options must be observed under the guest/version. The companion's topology template keeps a fixed admitted domain and does not simulate aging timers or every multicast control feature.

### H-04 — VLAN membership defeats same-prefix intuition

Declare VLAN filtering enabled; untagged Client ingress PVID 10 and untagged App ingress PVID 20. Ports are not jointly members of one bridging domain. Even if both configured IP addresses are 10.20.0.x/24, the declared neighbor broadcast/frame cannot cross this separation as one same-domain path.

| Port | Untagged ingress classification | Allowed domain |
| --- | --- | --- |
|vClient |VLAN 10 |10 |
|vApp |VLAN 20 |20 |

Changing a route on Client does not automatically join two VLAN domains. Either place the intended endpoints in one explicitly admitted domain, or design an L3 router between distinct address domains with its own routes/policy/return. Record tagged/untagged egress and membership too; a PVID label alone is not the entire VLAN configuration.

### H-05 — Separate routed networks behind a bridge owner

Now declare Router has an L3 address/interface for VLAN 10 and another for VLAN 20; Client 10.10.0.2 and App 10.20.0.2 use their adjacent gateways. Routed delivery changes link headers and decrements TTL, and Router FORWARD policy matters.

| Hop | IP endpoint pair | Frame recipient | Owner decision |
| --- | --- | --- | --- |
|Client output |10.10.0.2→10.20.0.2 |VLAN 10 gateway |Client route/neighbor |
|Router egress |Same pair without NAT |App MAC in VLAN 20 |Router route/FORWARD/neighbor |
|App reply |10.20.0.2→10.10.0.2 |VLAN 20 gateway |App's own default |

This is not H-02's bridge-only path. A namespace can own bridge and route objects without every packet using both. Diagrams must state which traffic is addressed to which L3 interface and where VLAN enforcement occurs.

### H-06 — Container bind versus published target

Declare App's service listens only App 127.0.0.1:8000. Router publication maps an external 8080 tuple to App 10.20.0.2:8000. The target address does not match that loopback-only listener; a correct DNAT/FORWARD path can still fail at socket selection.

| Mechanism | Owner | Necessary correction in a future owned fixture |
| --- | --- | --- |
|Application bind |App process/namespace |Bind the declared destination or use a separately designed app-context proxy |
|Publication transform/proxy |Selected runtime/router |Inspect exact implementation and effective target |
|External policy |Namespace/kernel/application |Explicit allowed/denied contract |

Runtime publishing can depend on version, gateway mode and proxy/NAT choices. The source does not install Docker or promise one universal path. A wildcard App bind changes exposure within App; do not broaden an unrelated host listener as a shortcut.

### H-07 — Namespace reference lifetime

Declare provisioner creates named namespace LAB_S and server/capture children enter it. A retained descriptor/reference also points to it. Removing only its name can leave these processes/references alive; disappearance of `ip netns list` entry is not proof all sockets/resources were collected.

Lifecycle order is acquisition registration→stop admission→collect owned requesters/captures/server→release references/private mounts→remove owned names/links→read back owned absence. If cleanup fails, attach it to the original failure instead of silently claiming zero leftovers. An external guest-destruction path handles supervisor/VM failure. Broad process-text kills or guessed namespace names violate ownership even when they appear convenient.

### H-08 — Authority composition and inherited context

A worker moved only into a network namespace can still have its original filesystem/UID/PID context and authority. It may see files or signal actors outside the intended networking study under its ordinary permissions. Namespace-local CAP_NET_ADMIN and provisioner namespace/mount authority need a concrete user/context design; one capability label is not a universal setup permission.

| Boundary | Resource it organizes | Not automatically supplied |
| --- | --- | --- |
|Network namespace |Links/routes/sockets/policy |Filesystem/PID confinement |
|Mount namespace |Mount view |Separate kernel or universal UID isolation |
|PID namespace |PID view/lifecycle semantics |Network policy |
|Offline VM |Separate guest system under owned console |Proof every guest protocol/app is correct |

The lab admits trusted fixture code only. A mode 0700 directory controls access/clutter in its filesystem context; it does not contain hostile arbitrary code. This design states its trusted components and limits rather than overclaiming network namespaces as complete sandboxing.

### H-09 — A removed namespace name with retained references

Declare namespace nameLAB_S, one member server process and two registered descriptor references. Remove only the name: process1/references2 still retain the object. Collect the server but retain one descriptor: process0/reference1 still holds it. Release all references under the fixture: no registered retention remains. The model's “releasable” predicate is relative to its complete declared ledger; it cannot discover hidden real references.

| Step | Named /processes /references | Declared retention |
| --- | --- | --- |
|Acquired |yes /1 /2 |Retained |
|Name removed |no /1 /2 |Retained |
|Server collected, one fd remains |no /0 /1 |Retained |
|All owned retention released |no /0 /0 |Releasable in model |

Accepted socket references and bridge/veth endpoints need their own resource records. A failed release remains an error attached to the first failure; disappearance of a name listing does not erase it.

### H-10 — Bridge learning and unknown unicast

Router owns bridge ports pC and pS in VLAN10. A frame from MAC-C enters pC, allowing the declared bridge to learn MAC-C→pC. If MAC-S is already learned on pS, destination MAC-S selects pS. If unknown, the fixed eligible set floods toward pS; it does not send back to ingress pC under this template. Return MAC-S learns pS and selects the learned C port.

Change pS admission to VLAN20: VLAN10 delivery to S fails despite identical IP prefixes. FDB and admitted VLAN set must be inspected together. A learned MAC can still identify an unintended actor; application identity/authentication remains separate. The topology control is a finite domain/bind model, not a full bridge learning simulator or actual FDB inspection.

### H-11 — Correct VLAN membership, wrong egress tag representation

Declare C base eth0 sends untagged frames into bridge port pC, whose PVID is 10. App's address10.10.0.20 belongs to VLAN subinterface eth0.10, expecting tagged VLAN10; its base eth0 has no relevant IP listener/address. Both bridge ports admit VLAN10, but pS is incorrectly configured to emit VLAN10 untagged. Membership is correct while representation at the peer is wrong.

| Boundary | Negative tag path | Paired correct path |
| --- | --- | --- |
|C→pC |Untagged admitted as VLAN10 |Same |
|Bridge→App pS |Untagged output reaches App base eth0 |Tagged VLAN10 selects App eth0.10 |
|App neighbor/IP processing |No selected VLAN10 target; no useful ARP reply/TCP acceptance |App address/allowed socket can respond |
|App→bridge→C |No successful request-derived reply |App tagged10 ingress, pC untagged egress to C base eth0 |

Before asserting TCP SYN reached App's socket, first establish neighbor discovery and the correct subinterface capture scope. Fix only pS's declared owned egress tag policy under a future release, keeping addresses/membership/readiness unchanged. A shared arithmetic prefix or matching PVID does not compensate for wrong peer tag expectation. The topology control models domain/bind gates only; it does not simulate full VLAN classification.

### H-12 — Socket namespace differs from a moved process context

Declare process P creates/listens socket fd3 in network namespace N1 on N1 address192.0.2.20:8000. P later performs an authorized setns transition to N2. Its current network context for **new** sockets is N2, but fd3 still refers to the socket created in N1. Changing process membership is not recreating or rebinding that socket.

| Object/operation | Network owner | Delivery/lookup consequence |
| --- | --- | --- |
|Existing fd3/socket |N1 creation context |N1 address/bind/routing/socket path |
|P after transition |Current context N2 |Does not move fd3's underlying socket |
|New socket fd4 |N2 when created there |N2 local addresses/routes/policy |
|Close only one duplicate fd3 reference |Existing socket still N1 if other refs remain |No complete collection claim |

A request arriving at N2's identical address text cannot be assumed to match N1's fd3 listener. An N1 request can still reach the retained N1 socket under its own route/policy/return conditions. The selected Linux source passes the current creation net namespace into socket creation and associates allocated sockets with that namespace; this is a source explanation, not a live setns result. Read Linux015 reference ownership first and verify exact capability/thread/namespace rules before any future fixture. Neither namespaceRefs nor topologyOwner implements setns or every syscall/network object.

## Exercises with complete solutions

**P1:** same-link Client/App, bridge br0 and on-link routes: whose MAC does Client resolve? **Solution:** App's, provided admitted shared domain; it does not resolve Router merely because Router owns br0. **P2:** App namespace 127.0.0.1 versus Router 127.0.0.1? **Solution:** different contexts and possible socket objects, regardless of identical text.

**D1:** same /24 addresses but PVID 10/20, neighbor fails. **Solution:** the shared-link premise is false. Inspect full VLAN membership/tagging and bridge state; arithmetic prefix equality cannot fix L2 separation. **D2:** publication maps to App eth0 but listener lo-only. **Solution:** locate actual App bind/family; change the declared owned app target/bind or design an explicit proxy, retaining policy/application gates.

**G1:** design a cleanup ledger. **Solution:** register namespace identities/references, paired link ends, bridge/ports/VLAN membership, owned tables/files and exact children at each acquisition. Stop admission, collect/release in dependency order, retain missing/failed acquisition and cleanup errors, verify owned absence and use external VM teardown for crashes. **G2:** state isolation requirements for untrusted code. **Solution:** the trusted offline networking fixture supplies no hostile-code execution authorization. A separate design must define UID/filesystem/PID/kernel authority and enforcement, not claim that network namespaces or a temporary directory already provide it.

## Additional topology exercises and full solutions

**P3:** Name absent, zero processes, one registered fd: collected? **Solution:**not yet. The object remains retained by that reference. Release the actual owned reference, then verify all declared retention and resources; name absence alone proves less.

**P4:** Unknown destination MAC with admitted pC ingress/pS egress in VLAN10: choose an IP default? **Solution:**the declared bridge floods eligible L2 egress pS; it does not choose an IP route merely because the destination is unknown. At the endpoint, IP/socket/policy still apply.

**D3:** VLAN10/20 prefixes are made equal to “fix” bridge delivery. **Solution:**arithmetic equality cannot merge admitted link domains. Inspect tags/PVID/FDB/admitted ports; either restore the intended shared domain or design an explicit L3 route with different coherent addressing and replies.

**G3:** Design cleanup across namespaces and app sockets. **Solution:**record exact namespace/name/process/fd/socket/veth/bridge/VLAN/table acquisitions. Stop admission, collect owned children and accepted connections, release references and topology in dependency order, preserve partial failures and verify exact owned absence. External guest teardown handles crashes; no broad host process kill or unscoped flush.


## Checkpoint and evidence limits

Locate interface, bridge/VLAN, route, listener and policy owners in one explicit topology. Trace a bridge-only request/reply and a routed VLAN request/reply, then explain publication and cleanup failure cases. The topology-owner panel follows the full cases. Carried S21–S25 and [Linux bridge documentation](https://docs.kernel.org/networking/bridge.html) supply interfaces. Implementation/version-dependent container publication is a future frozen extension, not current runtime evidence.
