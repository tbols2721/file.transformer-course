# SSH client configuration and ProxyJump ownership

Source02 candidate. Prerequisites: [session argv/streams](sessions_remote_commands_stdio.md), [keys and trust](keys_host_identity_agents.md), NET-B policy lookup and NET-D names. Next read [the full forwarding chapter](../units/05_ssh_forwarding_and_connection_ownership.md) and [L/R/D](local_remote_dynamic_forwarding.md). No configuration was inspected or changed on the real host.

## Terms and evaluation model

A **Host alias** selects a client configuration pattern; **HostName** identifies the selected transport destination; **User** selects the remote account; **Port** selects its listener. **Precedence** describes where the first usable scalar value came from. A **matching block** contributes only if its selector matches. Most scalar directives take their earliest value, with command-line values preceding user/system files. IdentityFile is an accumulating exception. This is configuration selection, not account authentication or packet delivery.

The config control supports exactly two literal block orders for alias course/other, optional CLI user/port and a stated system-file participation choice. It refuses Include, Match exec, canonicalization and arbitrary directives/pattern grammars. Its template values are named public fixture labels, not actual paths/keys. `ssh -G` evaluates and prints configuration without logging in, but arbitrary evaluation can run commands/lookups. Hypothetical inspection therefore selects only a known owned safe template; it is never executed here.

A **jump host** carries a selected forwarding connection. C authenticates J and then separately verifies/authenticates final H through the carried final SSH stream. The kernel connection J→H has J's source, while final SSH cryptographic/session ownership remains C/H. A hostname for J is a client-side lookup; the finite proxy template uses numeric J and passes its literal final target to J's connector, excluding client canonicalization. Agent forwarding is a different capability delegation, not a prerequisite of this local-signing design.

## Worked cases

### SC-01 — First obtained scalar values

Known file order: Host course sets User reader/Port2222; Host* later sets generic/22. For course, reader/2222 are retained. Reverse blocks: generic/22 are obtained first and stay. For other, only the wildcard applies. A CLI Port2200 is obtained before either file, so it wins without erasing a file's first User.

| Alias/order | User | Port | Why |
| --- | --- | ---: | --- |
|course, specific first |reader |2222 |Specific value first |
|course, default first |generic |22 |Broad value already set |
|course, CLI 2200 |First matching file User |2200 |Command-line scalar precedence |

This differs from “last matching block wins” and from IP longest-prefix lookup. The control names each chosen value's source; it does not inspect every OpenSSH setting. HostName is independently selected and needs route/neighbor/host-trust evidence later.

### SC-02 — Identity accumulation and effectful config refusal

Specific IdentityFile course-key and wildcard fallback-key both contribute in the declared order; reversing blocks reverses that list. IdentitiesOnly=yes restricts offered identity selection to configured identities, including appropriate ready agent signers; it does not turn public files into private signers or grant account authorization.

A Match exec entry is outside the model and refused. An unknown Include cannot be safely guessed as a no-op: its file content, lexical inclusion order and effects require separate source review. Canonicalization can change names/evaluation. The hypothetical recipe `ssh -G -F OWNED_SAFE_CONFIG course` uses `-G` for evaluated config and `-F` for an alternative user file, which excludes the usual system file under that documented client interface. Printing a config is not proving zero side effects for arbitrary files, so no recipe is run.

### SC-03 — Two trust gates through one jump

C192.0.2.10 opens SSH to J192.0.2.30:2222. J is permitted to open TCP from its10.20.0.1 source to H10.20.0.2:22. Final SSH bytes are generated/verified by C and H through the J carrier. Ready routes/forward permission and user signers are declared.

| Layer | Endpoint/connector | Trust decision |
| --- | --- | --- |
|Outer SSH |C→J |C verifies J and authenticates jump account |
|Forward carrier |J→H TCP |J policy, target lookup and route |
|Final SSH |C/H protocol over carrier |C independently verifies H and authenticates final account |

Changed final H key refuses even if J's key matches. A failed J target route prevents the final handshake, so no H identity result may be invented. The jump owns network availability but must not become an authority that authenticates any final server by assertion.

### SC-04 — Options and resolver ownership are per hop

A command-line `-p 2222` selects the final destination port in the declared ssh call; it is not a promise J also listens2222. Use reviewed per-host settings for J. Under the literal proxy target name final.lab.test, J's target connector resolves that name in this fixed no-canonicalization template; C's target SSH configuration still owns intended final host identity.

If J lacks that mapping, an outer SSH login can succeed while final target connection fails. A C-only DNS query cannot prove J resolves it. Supplying a numeric target removes that particular lookup without authenticating H. No personal proxy, DNS setting, SSH config or agent is changed by this control. [ssh_config](https://man.openbsd.org/ssh_config.5) and [ssh](https://man.openbsd.org/ssh.1) provide current upstream interfaces; exact Linux package support remains a future selected input.

## Exercises and complete solutions

**P1:** CLI User operator, specific reader first, no CLI Port: effective pair? **Solution:**operator/2222; each scalar is selected independently. Identity entries remain their documented accumulating list.

**P2:** Verified J, changed unverified H: final session accepted? **Solution:**no. Final host authentication is independent; outer authentication cannot replace it.

**D1:** Wildcard first then specific is treated as specific-first preference. **Solution:**trace actual first value rather than apparent specificity. Reorder only a reviewed owned file in a later release; no config edit occurs here.

**D2:** ssh-G is run on unknown Match exec config because “it only prints.” **Solution:**evaluation can execute that predicate. Source-review the exact owned subset and refuse unsupported features; no blanket zero-effect claim.

**G1:** Design a two-hop identity record. **Solution:**record J/final aliases, actual destinations/accounts/ports, trusted identities/signers and per-hop configuration, forwarding/lookup route and final session predicate. Separate transport success from H's trust/application result.

**G2:** Diagnose final lookup failure without forwarding an agent. **Solution:**retain successful C→J setup, literal carried target, J resolver/route/listener and final handshake stage. Local signers can authenticate both sessions; delegation is a separate threat/authority decision, not the fix for a missing name.

## Checkpoint

Calculate one config from order/CLI values and draw all three proxy layers with separate trust owners. The config/proxy controls calculate only these declared subsets, not a real parser, SSH login, key verification or name lookup. Full cases precede controls; proceed to forwarding with those prerequisites intact.
