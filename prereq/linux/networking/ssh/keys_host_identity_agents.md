# SSH keys, host verification and delegated agents

Source02 candidate. Prerequisites: [sessions](sessions_remote_commands_stdio.md) and the distinction between transport identity and application truth in NET-D. Next: [configuration and ProxyJump](client_configuration_proxyjump.md). Keys K1/K2 and signer I1 below are labels only, not actual key material. No key file, agent, trust record or authentication was created.

## Terms, trust directions and prerequisites

A **key pair** has a private signing capability and public verification identity. **User authentication** proves an allowed user identity to H; **host authentication** proves the intended H identity to C. A **fingerprint** is a digest identifier for a public key, not evidence that the key belongs to the intended host unless its expected value comes through a trusted path. A **known-hosts record** stores a trust association; blindly obtaining a network key does not create authenticated provenance.

A **passphrase** protects a private-key file at rest. An unlocked agent can perform authentication signing through its Unix-domain socket under its access/policy; it is a separate live capability. An agent's public identity listing does not expose private bytes, but socket access can allow use of the signing capability. **Agent forwarding** delegates that access through SSH to a remote context. **Confirmation/lifetime/destination constraints** are selected supported controls, not a universal guarantee against a privileged delegated host or every credential type.

First authenticate the expected server key/CA through a trusted administrative/fixture channel. Then select the intended user signer and account authorization. Application resources may still require independent credentials and permissions. The TCB includes trust acquisition, key/agent/client/daemon configuration, owner files/UID/socket, and any delegated hosts. The session control uses declared categories verified/unknown/changed and ready/locked/public-only/agent-ready; it validates no cryptography or secrets.

## Argument vocabulary and hypothetical key management

```text
ssh-keygen -t ed25519 -f OWNED_NEW_KEY -C course-fixture
ssh-keygen -lf OWNED_PUBLIC_KEY
ssh-keygen -F '[HOST]:2222' -f OWNED_KNOWN_HOSTS
ssh-add -t 300 OWNED_PRIVATE_KEY
```

`-t` in keygen chooses key type; `-f` names the owned output/input appropriate to that subcommand; `-C` is a comment. `-l` requests a fingerprint listing. `-F` searches a host/port association. For ssh-add, `-t 300` declares a selected300-second agent identity lifetime rather than a300-second remote command deadline. These recipes are unexecuted and require selected-version/owned-file conflict/authority review. Real passphrases never belong in argv, source, logs or screenshots.

## Provisioning and filesystem authorization roles

`authorized_keys` is a selected server-account public-key authorization store: it identifies allowed user signers and can carry account/key restrictions under its configured parser. `known_hosts` is a client-side host-trust store: it associates a server identity with an intended host/alias/port. Neither file is the user's private signer. C's private user key signs authentication; H's private host key authenticates the server. The corresponding public material belongs in the appropriate trust/authorization association, not by copying a private key to every destination.

First-login bootstrap needs an already authenticated administrative/console/owned provisioning channel, or a separate initially authorized credential. Merely possessing a new public key cannot install itself into an untrusted server/account. The administrator must bind that public identity to the intended user and selected allowed operation. Independently acquire H's host identity as well; user-key provisioning does not authenticate H to C.

In the selected Linux/OpenSSH fixture, review file/directory owner and effective permissions for the account, home, .ssh directory, authorized-key file and private/control files. `StrictModes` checks ownership/modes for user authentication paths under the daemon's documented policy. In a selected simple mode-bit design,0700 gives the owner read/write/search on the private directory and no group/other permissions;0600 gives the owner read/write on the private-key file. Public authorization/trust files need integrity even when their contents are not secret. A common owned design uses those owner-only private objects, but a blanket chmod recipe is neither authority nor proof; inspect exact effective state and package/policy requirements first. Root ownership can be legitimate under a specific administrator-managed design. The fixture below declares one disallowed owner/writable condition, not every acceptable deployment mode.

## Worked cases

### SI-01 — Public identity is not a signer

H authorizes public identity I1 for reader. C has only that public file and no corresponding ready private signer/agent. Host trust can succeed, but user authentication cannot be manufactured from public data. Now C's specifically selected ready agent owns I1: the public file can select that signer under the reviewed client settings.

| Item | Owner /role | Proof it does not supply |
| --- | --- | --- |
|H public authorization |H account policy |C has signing capability |
|C public selector |C client |Private signature generation |
|C locked private file |C storage |Noninteractive unlock |
|C ready I1 agent |C capability socket |All H application permissions |

BatchMode excludes prompting in this model. A future actual passphrase prompt is another input stage, not an assumption that a locked file already signed. Retain offered identity and policy evidence, never secret bytes.

### SI-02 — First host identity through an independent authority

Declare intended H key K1 is published through a trusted fixture authority; the network presents K1. The host identity gate can pass under strict policy. If only an unverified ssh-keyscan result supplied K1, the mathematical fingerprint may match itself while the intended-host association remains unauthenticated.

Unknown key under the strict batch fixture refuses before user/session operation. A learner should name source of expected identity, actual destination/alias/port and verification policy. A host certificate/CA design needs its own principal/validity/revocation policy; this control does not parse one. User signatures and TLS service identity are different subsequent arguments, not replacements for first host trust.

### SI-03 — Authorized rotation versus an unexplained changed key

Known K1 differs from presented K2. Preserve the original failing association and operation. Obtain authenticated rotation evidence including intended host/port, old/new identity and authority, then update only the reviewed owned record. A different DNS target or interception could present the same symptom.

| Candidate explanation | Discriminating evidence | Unsafe shortcut |
| --- | --- | --- |
|Authorized rotation |Trusted authority binds K2 to intended H |Delete K1 and accept any key |
|Wrong destination |Actual peer/config/alias differs |Assume every change is rotation |
|Interception |Trust mismatch/path incident evidence |Treat keyscan collection as authentication |

`ssh-keygen -R` removes matching stored associations; removal itself verifies nothing. It is not performed here or proposed as a blind repair. Hashing known-host names hides casual text lookup, not the entire host/credential threat surface.

### SI-04 — Delegated agent versus local signing through a jump

C forwards a ready agent to J. An actor able to access the forwarded socket at J can request authentication operations under the agent's selected policies; not seeing private bytes does not remove that capability risk. Scope/lifetime/confirmation reduce specific exposure under supported versions but do not create universal account confinement.

Alternatively, C uses ProxyJump with locally held signers for J and final H. J carries the final stream without needing C's agent to be forwarded for that final client-side signing design. J remains an availability/routing trust dependency; C separately verifies H. Application access and process/file permissions still need explicit authorization. This is a comparison of authority location, not a claim that every jump design or hardware key is automatically safe.

### SI-05 — Correct public key, denied effective authorization path

Declare C has a ready signer I1 and strictly verified H. The administrator intended reader's authorized_keys to include I1, but the selected StrictModes=yes fixture finds its effective authentication path owned by an unrelated actor or writable contrary to the frozen policy. Public identity matching alone cannot establish accepted user authentication; the daemon can refuse this unsafe authorization source. This failure is different from a locked C signer or changed H host key.

| Field /owner | Required future evidence | What intent alone cannot prove |
| --- | --- | --- |
|C signer |Ready intended I1, no secret logging |Actual signature availability |
|H account/key policy |Effective AuthorizedKeysFile/restrictions |Correct account/operation authorization |
|H file path |Exact owner/modes and component traversal |Safe trusted authorization source |
|Daemon stage |Raw bounded authentication diagnostic/status |Accepted login from a file screenshot |

A future authorized correction repairs only the demonstrated owned account/path under reviewed policy, retaining original denied attempt. Then test allowed I1 plus an unauthorized identity and intended operation with exact output. Do not disable StrictModes globally or widen unrelated directories to make a test pass. This source inspects no real user/file/configuration and the identity control validates no filesystem modes.


## Exercises and complete solutions

**P1:** Verified H, locked private file, no ready agent, batch fixture: session ready? **Solution:**no usable signer under the premises. Host trust passes an earlier gate; user authentication remains unavailable/failed.

**P2:** Ready authorized signer but changed unverified host: proceed? **Solution:**no under the strict model. User capability does not authenticate the intended server; retain the changed-key incident.

**D1:** “The private key never left, so forwarded agent has no risk.” **Solution:**delegated signing operations can authenticate using that identity. Name socket access, agent policies and delegated-host trust instead of equating secret-byte nonexport with absence of authority.

**D2:** Fingerprint from scan equals fingerprint from the same scan: intended identity verified? **Solution:**that is self-consistency, not independent trust acquisition. Compare with an authenticated expected identity source.

**G1:** Design first-login evidence without logging secrets. **Solution:**record public fingerprint/authority, destination/account/port, selected public identity label, strict policy and readiness/actual status; exclude key/passphrase/token contents. Specify allowed session/body and denied identity controls separately.

**G2:** Design a rotation/agent lifecycle boundary. **Solution:**preserve old trust/failure, review authenticated new identity and narrow owned file update. Register agent/socket/identity constraints and lifetime, stop use/collect owned references and retain errors. Do not remove another session's identities or mutate global trust to make a test pass.

**D3:** The intended authorized_keys entry matches I1, so denied login is blamed on TCP. **Solution:** host/transport can already be ready while effective account/path policy refuses authorization. Retain daemon stage, selected account/key restrictions and actual owner/modes/readiness before changing any owned file. Correct only demonstrated policy state and test allowed/unauthorized identities; never hide the original refusal.

## Checkpoint

Draw both authentication directions, distinguish stored key protection from ready agent capability and explain one changed-key refusal. [ssh-keygen](https://man.openbsd.org/ssh-keygen.1), [ssh-keyscan](https://man.openbsd.org/ssh-keyscan.1), [ssh-agent](https://man.openbsd.org/ssh-agent.1) and [ssh-add](https://man.openbsd.org/ssh-add.1) define selected upstream interfaces. No actual signer, certificate validation, host verification or credential setup is established by this reading or control.
