# Networking for ML: a portable lab

This public lesson replaces an original machine-specific networking trace. Use a local test network you control; do not expose credentials, network identifiers or real hosts. Example documentation addresses use 192.0.2.0/24 and 2001:db8::/32.

1. Inspect your own interfaces with `ip -br addr` and routes with `ip route`. Explain IP address, prefix and default gateway. Keep outputs private.
2. Use `getent hosts example.com` to study name resolution. Predict whether DNS must succeed before connecting to a hostname.
3. Read `ss -lnt` to distinguish local listeners from established connections. For a local service you own, compare a loopback bind with a private-interface bind before opening any external access.
4. Read SSH documentation for host-key verification, key permissions and local forwarding. Use two test machines you control. Do not open ports or change firewall settings for this exercise.

Sources: [iproute2 documentation](https://man7.org/linux/man-pages/man8/ip.8.html), [OpenSSH client](https://man.openbsd.org/ssh), [OpenSSH configuration](https://man.openbsd.org/ssh_config).
