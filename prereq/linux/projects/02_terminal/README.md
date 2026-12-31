# A small terminal you can inspect

This project implements a real Linux pseudo-terminal connection, a bounded ASCII character-grid interpreter, a snapshot renderer, and an interactive curses frontend. It runs a supplied argument vector directly. The [lesson](../../lessons/03_build_terminal/008_building_a_pty_terminal.md) explains the mechanisms and has worked exercises.

From the workspace root:

```console
python3 linux/projects/02_terminal/test_terminal.py
python3 linux/projects/02_terminal/terminal.py --rows 3 --cols 12 -- /usr/bin/printf 'hello\rJ\033[2;1Hnext'
python3 linux/projects/02_terminal/terminal.py --interactive -- /bin/bash --noprofile --norc
```

The second command shows `Jello` on the first row and `next` on the second. The last command requires a real enclosing terminal. **Ctrl-] exits the local frontend.** Ctrl-C is forwarded as an input byte; the child's line discipline decides whether it becomes a signal. The program restores the enclosing terminal through `curses.wrapper` on ordinary return, exceptions, and handled external INT/TERM/HUP signals. SIGKILL, power loss, or a forcibly killed interpreter cannot run Python cleanup.

To run your own shell inside your own terminal:

```console
python3 linux/projects/02_terminal/terminal.py --interactive -- python3 linux/projects/01_mini_shell/mini_shell.py
```

The shell's foreground-only and parsing restrictions still apply. A terminal does not supply missing shell job control or Bash expansion.

## Declared screen language

| Input | Implemented effect |
| --- | --- |
| Printable ASCII bytes 32–126 | One cell each, delayed wrap, scroll at bottom |
| CR, LF, BS, TAB | Column reset, downward movement, one-column backspace, next eight-column stop |
| CSI A/B/C/D | Relative cursor movement clamped to the screen |
| CSI H/f, CSI G | One-based row/column positioning or column positioning |
| CSI 2 J | Erase all cells without moving the cursor |
| CSI 0/1/2 K | Erase right/left/all of the current line, including cursor cell |
| CSI m | Consumed; colors/attributes intentionally not represented |
| OSC through BEL or ESC-backslash | Consumed without title/clipboard/other effects |
| Other controls or non-ASCII bytes | Ignored; they are not executed or printed literally as escapes |

CSI starts with ESC followed by `[`. OSC starts with ESC followed by `]`. The parser retains its state across arbitrary read boundaries. CSI storage is limited to 64 bytes; after overflow it discards until a final byte. Parameters are bounded. OSC contents are discarded incrementally without accumulating a string. Screen sizes are restricted to 2–200 rows and 2–300 columns. There is no scrollback buffer.

This is a defined educational subset, **not full VT100, xterm, ANSI, or Unicode compatibility**. The child receives `TERM=vt100` as a practical baseline but that describes more features than this emulator implements. Full-screen applications can render incorrectly. A production terminal needs a matching terminfo description or much broader emulation. Missing features include UTF-8 decoding and cell widths, attributes, alternate screens, scroll regions, richer key protocols, bracketed paste, selection, clipboard, mouse, and a graphical frontend. Resize preserves the top-left intersection and clamps the cursor; it does not reflow prior text.

## Process and resource contract

`launch` uses `pty.fork`; the child gets a controlling terminal and executes the supplied argv. The parent owns the master and direct child PID. It reads asynchronously, handles Linux's end-of-slave EIO convention, closes the master, and reaps the child. Snapshot mode has a deadline and byte budget. Interactive mode has a bounded input backlog and continues until PTY closure or the local exit key; it is a session, not a timed batch job.

Cleanup closes the PTY, signals the original child's process group with bounded escalation, and waits for the direct child. It is not a general descendant supervisor: a deliberately detached session or differently grouped descendant requires stronger lifecycle management. The child runs with the user's ordinary privileges, filesystem/network access, and inherited environment. Neither the parser nor PTY is a sandbox. A tool harness that executes untrusted programs must add independently enforced isolation and policy.

## Evidence

The [test suite](test_terminal.py) contains hand-derived grid checks, fragmentation comparisons, bounded random-byte checks, real PTY properties, child status and launch-failure checks, capture limits, direct-child reaping, external-directory invocation, and nested interactive keyboard, child Ctrl-C, local Ctrl-], external SIGTERM, and terminal-restoration checks. REPORT.md (not included in public edition) records observed verification and limitations. A successful nested PTY test verifies the exercised frontend path; it is not broad graphical or terminal-compatibility testing.
