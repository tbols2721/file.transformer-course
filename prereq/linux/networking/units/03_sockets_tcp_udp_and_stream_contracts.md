# NET-C — Sockets, TCP streams and UDP messages

Source02 expanded candidate (2026-10-06; full Source01 prose retained). Prerequisites: [two-direction routes](02_frames_neighbors_and_bidirectional_routes.md), [descriptor references](../../lessons/07_descriptors/015_descriptor_references_and_exec_inheritance.md) and [process ownership](../../lessons/08_job_control/016_process_groups_sessions_and_terminal_ownership.md). Next: [names and application identity](04_dns_dhcp_tls_and_application_identity.md). All transcripts and ports here are hand declarations; no server was started.

## Learning goals and mental model

A process accesses a socket through a file descriptor. The descriptor number is local to that process; inherited/duplicated descriptors can refer to the same underlying socket. A socket has protocol/family/state and can be associated with addresses/ports. A listening socket accepts connections; each accepted TCP connection is a distinct socket object with its own endpoint pair. It is not another name for the listener or a guarantee the application validated a request.

Think of TCP as an ordered byte conveyor with connection establishment and failure handling. Its boundaries are byte positions, not your write/read call boundaries or semantic records. UDP preserves datagram boundaries but does not provide TCP's connection establishment, reliability or ordered stream. A UDP socket can be “connected” to select a peer without performing a TCP handshake. Model reliability and application completion separately: neither TCP delivery nor a successful local UDP send supplies a valid inference result. The **trusted computing base (TCB)** is the collection of components whose correct behavior this argument relies on: here the kernel, application/framing code, supervisor and selected configuration/evidence tools. Naming it makes assumptions visible; it does not prove those components correct.

## Terms and spoken notation

Read `(TCP, A,45000,B,8000)` as “a TCP flow from address A port 45000 to B port 8000 in this namespace.” A **bind** selects local address/port context. A **wildcard** such as 0.0.0.0 binds eligible local IPv4 addresses in that namespace; it does not authorize callers. **Ephemeral** means the client selects a temporary local port under kernel/application constraints;45000 is illustrative, not promised. A **SYN** requests TCP establishment; **SYN-ACK** acknowledges while proposing the other direction; the final **ACK** completes the ordinary three-way handshake. **FIN** closes one sending direction orderly; **RST** indicates an abort/refusal in its actual context. **Flow control** protects receiver capacity; **congestion control** responds to path capacity/loss. Neither supplies request authorization.

For a stream receive requesting a positive buffer length, return zero normally represents orderly stream EOF once pending bytes are drained. A zero-length requested read can return zero without proving EOF; record the requested count and API. A valid UDP datagram can carry zero bytes, so length 0 in that datagram context is not TCP EOF. Read the selected API/type before assigning meaning to one return value. Partial reads/writes, interruption, nonblocking readiness and errors must be taught before implementing clients. The socketLayer companion calculates finite ownership and acceptance gates and does not parse streams. The new streamFraming companion implements the separately defined printable-ASCII decimal-length/colon grammar. The binary-length and UTF-8 examples in C-05 remain fixed hand reading, not that implemented subset. It models neither sequence-number retransmission nor real syscall scheduling, and has no browser execution receipt.

## Translation practice

“fd7 means the same socket in every process”: wrong; record process identity and descriptor references. “listen succeeded, therefore HTTP works”: only listener setup succeeded. “recv returned 3 bytes, so a request has 3 bytes”: returned bytes are a stream fragment unless framing says otherwise. “UDP connect completed, so the server accepted”: selecting a peer does not provide an application acknowledgment. The correct translations retain namespace, object type, state and acceptance level.

## API contracts before implementing a socket loop

`socket(domain,type,protocol)` creates a socket and descriptor; `bind` associates a local endpoint; `listen` establishes a listener; `accept` obtains a distinct connection descriptor; `connect` initiates a client connection. Return values/status and errno belong to each call, not to an invented combined “network success” function. On Linux, an accepted socket does not inherit all listener file-status flags; explicitly arrange required nonblocking/close-on-exec behavior, for example through the appropriate accept4 flags in a reviewed implementation. Teach the flags before using a C wrapper.

For nonblocking connect, EINPROGRESS is an in-progress condition rather than completed failure or success. Later readiness requires checking socket SO_ERROR to determine the completed outcome. For send, a positive count advances the offset by exactly that many bytes; EAGAIN means wait under the bounded readiness/deadline policy, not restart from byte zero. An error after a prefix leaves remote completion uncertain. `poll` readiness is a hint at that time, not a record boundary or exclusive reservation for a thread. HUP can coexist with unread bytes; drain the selected stream until its actual EOF/error contract, with bounds.

The stream companion implements a deliberately small **application grammar**, not TCP: one or two decimal length digits (0…16, no leading zero except0), a colon, then that many printable ASCII payload bytes; at most8 frames/64 stream bytes. A `|` in the control denotes a receive-call boundary and is not a payload byte. The parser carries header/payload state across boundaries. EOF inside a frame is truncation; EOF at a frame boundary is a clean end in this fixture. UTF-8, binary payloads and a general HTTP parser are outside the subset. The same control shows a bounded two-attempt queue arithmetic for partial writes; a locally queued byte is not a remote acknowledged or semantically accepted byte.

## Worked cases

### C-01 — Listener and accepted socket ownership

Declare B 192.0.2.20:8000 listening through server descriptor 3. A 192.0.2.10:45000 connects under allowed routes/policy. After the ordinary handshake, an accept operation returns descriptor 4 in the server process. Descriptor 3 continues admitting other connections; descriptor 4 represents this one.

| Object | Local endpoint | Peer | Role / owner |
| --- | --- | --- | --- |
|B fd3 |B:8000 |No one fixed peer |Server listener |
|B fd4 |B:8000 |A:45000 |Accepted connection |
|A fd6 |A:45000 |B:8000 |Client connected socket |

Closing fd4 releases that reference to this connection; it does not close fd3. If a fork inherited fd4, closing one process's descriptor does not prove all references disappeared. Reuse Linux 015's descriptor graph rather than broad PID-text kills. Evidence needs inspected namespace/socket state and acquired child/descriptor ownership.

### C-02 — Loopback bind and wildcard exposure

B listens only at B 127.0.0.1:8000; A targets B 192.0.2.20:8000. Address matching fails for that listener, even if routing and policy permit the packet. A targeting 127.0.0.1 instead reaches A's namespace, not B.

| Bind / request | Predicted socket match | Additional gates |
| --- | --- | --- |
|B 127.0.0.1 /B external address |No for this listener |Actual reset/drop depends on policy/state |
|B 0.0.0.0 /B external address |Eligible IPv4 wildcard match |Routes, policy, handshake/body still required |
|B 127.0.0.1 /B loopback requester |Eligible match in B |Local peer/app authorization |

A development server should not change to wildcard merely because a tunnel target is wrong. First identify which namespace connects to the target. Loopback restricts bind exposure; it is not authentication against all local users or an OS sandbox.

### C-03 — IPv6 and V6ONLY are explicit inputs

Declare a B AF_INET6 listener at[::]:8000. A is an IPv4 requester. Under a selected platform setting allowing IPv4-mapped connections, it may be eligible for that listener; under IPV6_V6ONLY=true it is not. The hand model exposes these as declared template choices instead of inferring a system default from the text `[::]`.

| Fixture setting | IPv4 eligibility | IPv6 eligibility |
| --- | --- | --- |
|V6ONLY=true |No |Yes for otherwise valid IPv6 destination |
|V6ONLY=false with mapped support |Yes under this declared API/template |Yes |

Eligibility still does not establish policy or application success. Inspect socket family/options and both address-family routes in a future guest. A shortened `ss` line or an AAAA record cannot settle all of those facts. The parser/panel does not invent a family conversion for arbitrary strings.

### C-04 — SYN ingress versus accepted HTTP

For this separate routed variation, declare A 198.51.100.10→B 192.0.2.20:8000 through an otherwise working router, so A is off B's connected prefix. Remove B's explicit/default route to that original source and exclude alternate/policy-selected routes. The isolated control specifies B all/actual-ingress rp_filter 0, reads effective maximum 0 and verifies route absence/rules/tables each phase. Other endpoint policy/listener gates are declared allowed. This variation does not pretend that deleting a default route erases a same-link connected route in C-01.

| Stage | Hand prediction | Evidence limitation |
| --- | --- | --- |
|Link SYN ingress |Can occur |Names an observation point only |
|TCP matching |Expected under the declared allowed socket/policy |Not established by link capture alone |
|SYN-ACK return |Cannot route to A |No promise a reply was emitted |
|Ordinary complete handshake |No |No accepted fixture TCP connection |
|HTTP request/body |No accepted request/body |Do not call SYN bytes an HTTP request |

This differs from an already-established connection whose application later stalls. Separate those hypotheses before diagnosing delayed inference. A configured listener is necessary but not sufficient for either.

### C-05 — A length-framed byte stream

Declare protocol: two-byte unsigned big-endian length, then exactly that many UTF-8 payload bytes, maximum 16 bytes. Payload `cat` is 3 bytes, so message bytes are `00 03 63 61 74`. The sender might write all five at once; receiver calls might return `00`, then `03 63`, then `61 74`. Buffering must assemble the prefix and body across calls.

| Arrival | Buffered interpretation | Remaining requirement |
| --- | --- | --- |
|00 |One prefix byte |One more prefix byte |
|03 63 |Length 3; one body byte c |Two body bytes |
|61 74 |Three-byte body cat |Complete message; validate/decode |

A single read returning `00 03` has only the prefix, not an empty successful body. A declared length 17 is refused before allocating beyond the fixed contract. EOF after two body bytes is incomplete, not a padded result. UTF-8 byte length and character count differ for non-ASCII text; the protocol must specify which unit is encoded.

### C-06 — Partial writes and half-close

Suppose a send call accepts 2 of 5 buffered bytes. Advance the offset by 2 and retain the remaining 3; do not resend the entire buffer and duplicate the prefix. Retry behavior depends on blocking/nonblocking/interruption/error state and a total operation budget. A positive return is local acceptance of those bytes, not remote application completion.

Now A finishes its request and performs a write-side shutdown under a protocol that expects EOF-delimited request input. B can observe stream EOF after draining request bytes while A remains able to read B's response. Closing the whole socket immediately instead can discard the intended response path. A FIN describes one direction; a RST is an abort, not proof of an orderly full response. The TCB includes framing/supervisor logic as well as TCP; queueing or process failure can interrupt semantics after some bytes escaped.

### C-07 — UDP datagram and empty payload

Declare A UDP 45000→B:9000 sends request id 7 with payload `ECHO:7`. A successful send does not prove B received it; the fixed contract requires B:9000→A:45000 reply with the same identifier/exact bytes within the deadline. A wrong-id reply is not this request's success.

| Datagram observation | Contract interpretation |
| --- | --- |
|Local send succeeds |Local operation accepted |
|B captures datagram |Bytes at that boundary; app parsing still separate |
|Matched exact reply to A |This echo exchange meets declared response predicate |
|Zero-length UDP datagram |A valid empty datagram if admitted by protocol; not stream EOF |

Connected UDP selects a peer/default destination and affects API/error handling; it adds no SYN/SYN-ACK handshake. A retry can duplicate an effectful request, so idempotency belongs to the application protocol and owner, not to an optimistic timeout handler.

### C-08 — Receiver and path capacity constrain different things

Declare sender congestion window 12kB, receiver advertised window 8kB, and application ready to produce 20kB. A simplified in-flight ceiling is min(12,8)=8kB, not 20kB. Increasing application writes does not authorize more flight. If receiver drains and advertises 16kB while congestion limit remains 12kB, the ceiling becomes 12kB.

This arithmetic omits actual TCP algorithms, packets in flight, recovery and socket buffering. It teaches which owner supplies each constraint. A slow inference consumer can apply backpressure without a broken route; path congestion can limit a fast consumer. NET-I adds RTT/BDP. Record throughput bytes/time and application framing under a frozen experiment before claiming any measured capacity improvement.

An IPv6 loopback bind `::1` does not match an IPv4 loopback destination `127.0.0.1`, even when `IPV6_V6ONLY=0`. In this declared Linux dual-stack template, an IPv6 wildcard bind `::` with that setting can match mapped IPv4 requests. Loopback and mapped IPv4 addresses are distinct; the paired hand oracles retain the negative and positive separately. Effective host settings remain unobserved.

### C-09 — Trace a parser across arbitrary receive chunks

Bytes represent `3:cat0:5:hello`, received as `3:c|at0:|5:he|llo`. After chunk1, header3 is known and payload buffer is `c`, with 2 bytes missing. Chunk2 completes `cat`, then header0 immediately completes an empty payload. Chunk3 starts length 5 and buffers `he`; chunk4 completes `hello`. EOF at this boundary cleanly completes the declared fixture.

| Chunk | State after chunk | Completed payloads |
| --- | --- | --- |
|3:c |Need2 payload bytes |None |
|at0: |Await next length |cat; empty string |
|5:he |Need3 payload bytes |Prior two retained |
|llo |Await next length |cat; empty; hello |

No rule says each chunk is one TCP segment, write or semantic request. The parser's lengths count ASCII bytes, not a JavaScript Unicode character count applied to arbitrary text. This finite grammar rejects unsupported characters before making that equivalence.

### C-10 — Truncated suffix after a complete prefix

Receive `3:cat5:he`, then EOF. The first frame is complete; the second has only 2 of 5 payload bytes. Retain `cat` as an actually parsed prefix of this hypothetical stream, but mark the **whole fixture** failed/truncated. Do not print a shortened “hello” response or treat EOF as a delimiter completing that length-prefixed record.

If EOF has not occurred, exactly the same suffix is pending rather than truncated. The needed next action is await bounded future bytes, not invent a failure immediately or spin forever. A header `17:` exceeds this fixture's cap and is refused; `03:` violates the canonical length grammar. Every error names the parser/stream stage rather than asserting the kernel lost packets.

### C-11 — Partial writes and backpressure offsets

Application offers10 bytes to a model queue with capacity 4. First send accepts4, leaving offset 4 and6 bytes unsubmitted. Receiver drains3 of those queued bytes; free capacity becomes3. Second attempt accepts3 more, so total local acceptance7, pending3 and queue occupancy4. At zero capacity a selected nonblocking attempt would have no progress/EAGAIN under the assumed contract.

| Step | Accepted now | Cumulative offset | Queue occupancy |
| --- | ---: | ---: | ---: |
|First attempt |4 |4 |4 |
|Receiver drain |0 |4 |1 |
|Second attempt |3 |7 |4 |

Restarting the second write at offset 0 duplicates already submitted bytes. Advancing by the requested10 skips6 bytes. Neither local acceptance7 nor a writable event proves the peer read or validated7. Deadlines, cancellation and first-error preservation belong to the supervisor; TCP flow/congestion windows and the actual kernel queue are not simulated by this tiny accounting model.

### C-12 — UDP truncation and descriptor references

Declare one UDP datagram carries10 bytes while a receive buffer holds 4. A datagram receive can return a4-byte prefix and discard the rest; it is not a stream read that leaves 6 bytes as the next portion of this datagram. In an appropriately selected recvmsg interface, truncation flags distinguish that case. A zero-length datagram is a valid datagram, unlike stream EOF. The application must define whether truncated records are rejected; fixed request id/body validation cannot use the discarded suffix.

Separately, parent fd3 and child fd7 refer to the same connected socket after a controlled duplication/inheritance. Closing fd3 alone leaves fd7 live. `shutdown` acts on the socket direction shared by these references; merely deleting one descriptor number is not equivalent. Return bytes and cleanup require the owner to collect all retained references. Linux015's object graph supplies this prerequisite, not a guessed global meaning for descriptor7.


### C-13 — Both endpoint states through an ordinary close

Declare a no-loss, nonsimultaneous TCP open/close. A actively connects; B has a listening socket and creates the connection's passive state. State labels refer to the connection, not every socket descriptor in the process.

| Event boundary | A connection state | B connection state |
| --- | --- | --- |
|A sends SYN |SYN-SENT |LISTEN before receive |
|B receives SYN/sends SYN-ACK |SYN-SENT |SYN-RECEIVED |
|A receives SYN-ACK/sends ACK |ESTABLISHED |SYN-RECEIVED until ACK arrives |
|B receives ACK |ESTABLISHED |ESTABLISHED |
|A finishes its sending direction/sends FIN |FIN-WAIT-1 |ESTABLISHED until FIN arrives |
|B receives FIN and acknowledges |FIN-WAIT-1 until ACK arrives |CLOSE-WAIT |
|A receives FIN acknowledgment |FIN-WAIT-2 |CLOSE-WAIT |
|B finishes/sends FIN |FIN-WAIT-2 |LAST-ACK |
|A receives FIN/sends ACK |TIME-WAIT |LAST-ACK until ACK arrives |
|B receives ACK, A later finishes its wait |TIME-WAIT then CLOSED |CLOSED |

During the half-close, B can still send its remaining response while A receives; a FIN closes one direction, not an authenticated complete application result. Missing acknowledgments, retransmission, simultaneous close (including CLOSING) and resets have different paths, omitted from this table. RST is an abort in its actual state/sequence context, not the ordinary FIN sequence or a universal TIME-WAIT promise. The companions implement socket gates/application framing, not this TCP state machine. [Primary TCP specification](https://datatracker.ietf.org/doc/html/rfc9293) supports the state vocabulary; no packet/state observation was made.


## Exercises and complete solutions

**P1:** server has listener fd 3 and acceptedfd 4; what does closingfd 4 change? **Solution:** it releases that process's reference to one connection, subject to other inherited/duplicated references. Listenerfd 3 remains. Inspect acquired object ownership rather than assuming descriptor numbers are global.

**P2:** frame `00 04 64 6f 67` arrives then EOF. **Solution:** length 4 but only three body bytes `dog`; reject incomplete message. Do not append a zero, accept a three-byte body or report complete inference.

**D1:** a UDP receiver maps every zero-length read to disconnect. **Solution:** it applied a stream contract to a datagram operation. Admit or reject an empty datagram under the application grammar, without inventing TCP EOF.

**D2:** server-link SYN plus missing reply route is reported “HTTP handler timed out.” **Solution:** first verify endpoint effective rp_filter 0/route absence and allowed listener/policy. No SYN-ACK return means no complete ordinary handshake/accepted HTTP request, so handler-delay diagnosis is unsupported by that evidence.

**G1:** design a bounded serving request format. **Solution:** choose an explicit encoding, length or delimiter grammar, maximum encoded bytes, request identity, status/result schema and exact truncation/error policy. Advance offsets after partial writes; buffer fragmented reads; validate length before allocation. EOF and timeout retain incomplete evidence. No arbitrary token string is trusted as a file path or command.

**G2:** distinguish path and receiver backpressure without tuning the host. **Solution:** in an owned future guest, freeze payload/requester/receiver behavior and record window/flight/capture plus application read timing. Compare a deliberately slow reader and the fixed path case separately. No measurement is supplied by the hand min-window calculation.

## Additional transport exercises and full solutions

**P3:** Parse `2:ok|1:!` with EOF. **Solution:** first chunk completes `ok`; second completes `!`; no pending header/body, so the whole declared fixture is complete. Chunk boundaries do not affect those payloads. A single combined chunk must produce the same grammar result.

**P4:** Offer12, queue capacity 5, drain2, two sends: cumulative local acceptance? **Solution:** first5, then2, total7; pending5 and final queue5. The drain creates exactly2 free slots. None of these arithmetic values is an observed TCP window or server receipt.

**D3:** A client reports connect success immediately on EINPROGRESS, then accepts a partial body at HUP. **Solution:** separate errors: inspect readiness plus SO_ERROR for connection completion; drain according to bounded stream semantics and require full framing before EOF. Preserve prefix and failing stage, never promote readiness/HUP into application success.

**G3:** Design a bounded receive/cleanup contract. **Solution:** cap frame lengths/count/total bytes, retain state across partial reads, distinguish pending/clean EOF/truncation/protocol refusal, apply supervised deadline and retain partials. Register every socket descriptor/reference and child; stop admission, collect requesters, shutdown/close under the ownership design and record secondary cleanup errors. Network namespace or process-name text alone cannot prove collection.



## Authority, evidence and checkpoint

Binding/listening, forwarding and application authorization have distinct enforcement points. The kernel implements socket matching and transport; the application implements framing/schema/authorization; the supervisor owns process/deadline/cleanup. The TCB includes all three plus trusted code/configuration. A local socket, even loopback, can expose a service to other actors in its namespace. Reconstruct descriptor/socket ownership, bidirectional tuples, one fragmented message and one ambiguous UDP timeout before moving on. The socket-layer panel follows the complete cases.

Primary interfaces: [socket](https://man7.org/linux/man-pages/man7/socket.7.html), [recv](https://man7.org/linux/man-pages/man2/recv.2.html), [send](https://man7.org/linux/man-pages/man2/send.2.html), carried S09–S11 and [TCP](https://www.rfc-editor.org/rfc/rfc9293).
