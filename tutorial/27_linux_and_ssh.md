# Linux and SSH: a portable primer

The original private SSH session and workstation logs are omitted from this public edition.

Work in a terminal on a computer you control. Learn to navigate directories, inspect files and permissions, and run local commands before connecting to a remote computer.

- `pwd`, `ls -la`, `cd` distinguish directories, ownership and modes.
- `id` shows your local identity. Keep its output private.
- `ssh -V` checks the SSH client version. Read [the OpenSSH manual](https://man.openbsd.org/ssh) and configure an example host with documentation address `192.0.2.10`, user `learner`. Replace it only with a machine you control.
- Verify the remote host key through an independent trusted channel. Do not disable host-key checking. Never disclose or commit private keys, personal fingerprints, real network addresses, or SSH session logs.
- Use one terminal to open a local lab connection and another to inspect your own process list. Record observations locally.

Sources: [OpenSSH client](https://man.openbsd.org/ssh), [OpenSSH configuration](https://man.openbsd.org/ssh_config), [GNU manuals](https://www.gnu.org/manual/manual.html).
