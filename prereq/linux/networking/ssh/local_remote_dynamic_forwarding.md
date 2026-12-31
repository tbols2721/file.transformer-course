# Local, remote and dynamic SSH forwarding in practice

Source02 candidate. Prerequisites: [configuration/jump trust](client_configuration_proxyjump.md), NET-C/D and [full NET-E](../units/05_ssh_forwarding_and_connection_ownership.md). Next: [transfers](sftp_scp_rsync.md). C is the SSH client and H the SSH server even when H initiates a forwarded application request. No listener, tunnel, proxy or server configuration is created here.

## Define the objects before drawing paths

A fixed **local forward (-L)** listens at C and asks H to connect a fixed target. A fixed **remote forward (-R)** requests a listener at H and asks C to connect its fixed target. A **dynamic forward (-D)** listens at C as a supported SOCKS service and obtains a destination from each application request. The SSH transport remains C→H. Each forwarding path contains separate requester/listener, SSH transport and destination connections; it is not DNAT of one original packet.

Read listener bind, listen port, target host and target port as four independent fields. A target 127.0.0.1 belongs to the destination connector's context. Requested/effective bind differ under policy. PermitOpen checks a destination request, PermitListen a remote listen request; local setup can precede destination denial. Loopback exposure still includes eligible local peers and needs application authorization. ExitOnForwardFailure addresses requested setup, not ultimate body readiness.

Hypothetical fixed recipe `ssh -N -T -o ControlPath=none -o ExitOnForwardFailure=yes -L 127.0.0.1:18000:127.0.0.1:8000 reader@HOST` names a standalone no-command/no-PTY client, a local loopback listener18000 and H-loopback target 8000. Its argv is source, not execution. Three leg hand tables use declared ports; actual allocation/readiness/trust/policy/response evidence remain future gates.

## Worked cases

### SF-01 — -L with two localhost meanings

C requester loopback51000→C18000 reaches the local forward. Existing C192.0.2.10:52000→H192.0.2.20:22 SSH carries channel bytes. H opens H-loopback53000→H8000. Exact REMOTE-DEV bytes return H app→destination socket→SSH channel→C listener/requester.

| Connection | Listener | Connector | Name owner |
| --- | --- | --- | --- |
|C requester→C18000 |C ssh |C requester |C local URL |
|C→H SSH |H sshd |C ssh |C for SSH hostname |
|H→app8000 |H app |H server-side SSH |H for named fixed target |

A C-only app mapping does not fix missing H resolution. A ready C listener and successful SSH login can coexist with H target down or PermitOpen denial. Retain setup/channel/connect/body separately; no kernel IP forwarding is required for this socket relay.

### SF-02 — -R moves listening, not SSH initiation

C app listens7000. C requests H loopback17000 forwarding to C loopback7000. H requester54000→H17000 triggers C-side connector55000→C7000 inside the existing C→H SSH transport. Exact CLIENT-APP bytes start at C and reach H's requester.

GatewayPorts=no can constrain H remote exposure to loopback; yes can force wildcard; clientspecified follows reviewed explicit request subject to other policy. PermitListen denial can prevent H setup itself. Target name lookup belongs to C, which opens that target leg. A server restriction on H's listener does not magically enforce every arbitrary C-side network destination policy; account/command capabilities require their own design.

### SF-03 — SOCKS domain versus local DNS

C's SOCKS listener1080 supports the stated OpenSSH TCP CONNECT comparison. H has app.lab.test mapping to H loopback8000; C deliberately lacks it. A domain-form request lets H resolve/connect. In selected local-DNS mode, C's application fails before producing a useful numeric destination request. A numeric127.0.0.1 request instead targets H loopback and requires no target DNS.

| Mode | Destination carried | Resolver | Result under fixed fixture |
| --- | --- | --- | --- |
|Domain |app.lab.test:8000 |H |Ready target/body can work |
|Local-DNS |Numeric only if C lookup succeeds |C |Fails on missing C mapping |
|Numeric |127.0.0.1:8000 |None for target |H loopback target |

The curl comparison is --socks5-hostname versus --socks5 with explicit exclusion of ambient proxies. It proves no universal browser DNS privacy, DoH behavior or UDP ASSOCIATE implementation. No real browser/proxy settings are changed.

### SF-04 — Allowed, denied and return controls

Both H8000 allowed and H8001 forbidden are ready. -L obtains its free local listener even when later PermitOpen denies8001. A -R PermitListen denial prevents remote listener setup, a distinct stage. Occupied C18000 is another setup failure, not the same destination-policy negative.

For a positive require actual complete requester/target transport and exact body, not only a quiet SSH terminal. For a denied path corroborate effective policy/request and ready forbidden listener; absence/down cannot prove policy denied it. Both positives and negatives need owned collection and preserved partials. The forwarding controls expose declared owners/policies while future native evidence records actual tuples/statuses.

## Exercises and complete solutions

**P1:** -R fixed hostname destination: resolver? **Solution:**C, the connector side. H owns listener17000; C still initiated SSH.

**P2:** Domain SOCKS request with missing H mapping but C mapping exists: pass? **Solution:**not this fixture; H owns the carried-name lookup. C mapping applies only to the selected local-resolution path, not magically to H.

**D1:** PermitOpen denial is reported as no -L listener. **Solution:**separate free local setup from later channel denial. ExitOnForwardFailure cannot attest destination authorization/health.

**D2:** GatewayPorts=yes with requested loopback is called narrow bind. **Solution:**effective remote template is wildcard; inspect actual effective config/listener in a future owned guest and test authorized peers. Requested text alone is not enforcement.

**G1:** Design a forward ownership diagram. **Solution:**label every connection source/listener/connector, target resolver, host/application identity, routes in both directions and response path. Do not draw a channel as a NAT rewrite.

**G2:** Design allowed/denied acceptance. **Solution:**ready allowed and forbidden targets, literal request policy/bind, separate setup/transport/channel/readiness stages, exact body and denial attribution plus first-error/cleanup records. A simulation is not native evidence or isolation.

## Checkpoint

Explain all three options and the two different localhost owners, then derive a setup-success/body-failure case. [OpenSSH interfaces](https://man.openbsd.org/ssh.1), [server policy](https://man.openbsd.org/sshd_config.5) and [curl](https://curl.se/docs/manpage.html) support selected upstream semantics. The [future SSH protocol](../labs/SSH_PROTOCOL.md) remains a fourteen-case specification, not an executed guest fixture.
