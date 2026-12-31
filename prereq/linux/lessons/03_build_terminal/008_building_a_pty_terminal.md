# 008 Build a pseudo-terminal and screen interpreter

## Prerequisites

Read Bash lessons 001–006 and [the small-shell lesson](../02_build_shell/007_building_a_small_shell.md). The implementation uses the Python course's [values and types](../../../lessons/04_python/031_values_names_and_types.md), [functions](../../../lessons/04_python/034_functions_scope_and_contracts.md), [exceptions and tests](../../../lessons/04_python/035_errors_modules_and_testing.md), and [classes](../../../lessons/07_scientific_python/060_classes_methods_and_object_contracts.md). You need lists, dictionaries, loops, byte strings, methods, and exceptions. Python is the implementation language here; later Linux stages reimplement the underlying interfaces in C.

An **ASCII byte** is a number from zero to 127 with an agreed character or control meaning. Python `bytes` stores immutable byte values; iterating it yields integers. `bytearray` is mutable byte storage. This project deliberately handles printable ASCII as one character per cell, rather than pretending bytes equal characters for every encoding.

## Learning goals

Trace a keystroke through a terminal into a shell and trace program output into screen cells. Build a PTY-backed process connection, distinguish canonical and raw processing, explain signals and controlling terminals, implement an incremental escape parser, and test interactive cleanup. State the supported protocol and the gaps before calling a program a compatible terminal.

## Mental model

Use two connected machines in your mental picture. One machine interprets keyboard bytes and program output. The other interprets shell source and launches processes. They can be separate programs because their interface is a stream of bytes plus terminal-control operations.

```text
keyboard -> frontend -> PTY master -> kernel line discipline -> PTY slave
                                                               |
                                                        shell or program
                                                               |
screen <- grid/parser <- PTY master <- terminal output processing
```

The **frontend** receives user input and draws pixels or character cells. This project uses curses to draw inside an existing terminal; a later frontend will draw its own window. The **emulator** maintains cursor and screen state according to output controls. The **shell** parses commands. The **kernel terminal subsystem** handles terminal device behavior. None is interchangeable with the others.

This picture omits buffering, scheduling, and control operations, so do not infer that every key immediately becomes a read result or every write instantly becomes a painted character. That gap is exactly why we need explicit state and tests.

## Speaking the language

- **PTY**, spoken “P T Y”: a pseudo-terminal pair. The master is the emulator-side endpoint; the slave is the terminal device presented to the child. “Slave” here is the historical API term, not a different permission model.
- **File descriptor:** a process-local integer handle. The child ordinarily sees the terminal as descriptors zero, one, and two; the parent holds a different descriptor for the master.
- **Line discipline:** kernel terminal processing of input/output bytes and special characters. It can collect a line, echo input, or turn the interrupt character into a signal.
- **Canonical mode:** input normally becomes available as completed lines, with configured line-editing behavior. **Raw mode:** a collection of settings disabling many such transformations; it is not merely “fast mode.” Exact flags matter.
- **Session and process group:** kernel groupings used for terminal ownership and job control. The terminal has a foreground process-group identity. The shell's job table is a separate userspace structure.
- **Controlling terminal:** the terminal associated with a session. Merely attaching a pipe to standard input does not create one.
- **CSI:** control sequence introducer, here the bytes ESC and `[`. **OSC:** operating-system command introducer, here ESC and `]`; this implementation consumes such sequences without performing their requested effects.
- **Incremental parser:** a parser that retains unfinished state across calls. A read ending after ESC does not imply the stream ended or the sequence is invalid.
- **Reaping:** collecting a child's termination status with a wait operation. Closing a descriptor is not the same operation.

Read `ESC [ 2 ; 3 H` aloud as “position the cursor at row two, column three.” Its row/column parameters are one-based. The internal Python grid is zero-based, so that address maps to `cells[1][2]`. Say which coordinate convention you mean before translating.

## From a pipe to a terminal

A pipe provides a byte stream and EOF when its writers close. A terminal also has attributes, special-character processing, size, foreground groups, and terminal-specific control operations. Programs can ask whether a descriptor refers to a terminal and can choose different buffering or presentation behavior. A redirected shell and an interactive terminal shell can therefore behave differently with identical command text.

Linux's [PTY documentation](https://man7.org/linux/man-pages/man7/pty.7.html) defines the paired interface. Python's [PTY module](https://docs.python.org/3/library/pty.html) supplies the fork helper used by this project. The implementation creates the PTY and child together, sets the child's window size, and directly executes its argv. It does not construct shell source from that argv.

The child branch of a fork receives zero as the fork result; the parent branch receives the child's PID and the master descriptor. The child replaces its program with the requested executable. A failed replacement writes a short diagnostic and exits 127 with `os._exit`, which avoids running the parent's Python cleanup handlers in the forked branch. The parent marks its master nonblocking so readiness checks and partial operations can coexist with keyboard handling.

The test child checks `isatty` on all three standard descriptors, reads its terminal size, and compares its session/process-group identities with the controlling terminal's foreground group. Those are observations of the launched process; the existence of the helper function alone would not prove the setup worked.

## Canonical input and interrupt characters

If canonical input and echo are enabled on the child's terminal, typing `abc` can make letters visible before the child's input routine returns. The kernel can echo those letters while keeping the incomplete line buffered. Pressing Enter completes the line. Echo therefore does not prove the child consumed input.

Our frontend puts the **outer** terminal into raw mode so Ctrl-C arrives at the frontend as a byte instead of immediately interrupting the frontend process. It writes that byte to the **inner** PTY master. With ISIG and the interrupt character configured on the inner terminal, its kernel processing generates SIGINT for the inner foreground group. This is why the interactive test expects the child Python program to catch `KeyboardInterrupt`. Turning off inner ISIG would change that interpretation.

The [termios manual](https://man7.org/linux/man-pages/man3/termios.3.html) is the interface reference for these attributes. A terminal emulator should not pretend that forwarding byte three and sending a signal to one hardcoded PID are equivalent. Shell job control can change the foreground group.

## A screen is mutable state

`Screen` owns a rectangular list of rows, a zero-based cursor, delayed-wrap state, parser state, and a bounded CSI buffer. Rendering returns lines from the cells; it does not forward child escape bytes to the enclosing terminal.

A printable byte writes at the cursor. At the final column, we mark wrap pending and leave the cursor there. The next printable byte wraps to column zero on the next row. A carriage return can cancel pending wrap and return to column zero without moving downward. Line feed moves downward while retaining the column. At the bottom, downward movement removes the top row and appends a blank row. This is a deliberately defined state machine, not an assertion that all terminals implement every edge identically.

Backspace moves the cursor left but does not itself erase a cell. Tab advances to the next eight-column stop, clamped to the right edge; it does not insert tab characters into the grid. CSI cursor operations clamp to valid coordinates. CSI `2J` erases cells but does not home the cursor. Erase and movement are separate operations.

On resize, the implemented policy copies the top-left intersection into a new grid and clamps the cursor. It does not reconstruct logical paragraphs or reflow old lines. A richer terminal must define those policies and store enough history to implement them.

## Read boundaries do not define protocol messages

Suppose one read returns `ESC [` and the next returns `2 ; 3 H X`. The parser must remember that it is inside a CSI sequence, parse the parameters, move the cursor, then print X. A parser that treats each read as a complete string will sometimes display controls or lose movement depending on scheduling.

The implementation has text, escape, CSI, overflow-discard, OSC, and OSC-escape states. It accepts at most 64 CSI parameter bytes. Larger sequences transition to discard state until a final byte. OSC content is consumed without storage until a terminator. These rules bound parser memory even if the child writes a huge unfinished title request. Screen memory is also bounded by validated dimensions. The byte budget limits total captured output in snapshot mode; parser storage bounds alone do not limit CPU time or child execution.

An unsupported control is consumed or ignored according to the declared subset. This project does not provide Unicode decoding, cell-width handling, full color attributes, alternate screens, or terminal compatibility. `TERM=vt100` is a practical child hint, and is broader than our implemented features. That mismatch is explicitly part of the remaining engineering work.

## Readiness, lifetime, and cleanup

`select` tells the event loop which descriptors may make progress. A readiness result is not a promise that all pending input can be written. Nonblocking writes can be partial; the frontend removes only the written prefix from its queue. A temporary inability to read or write is different from EOF.

Linux can report EIO when reading the master after the slave side has closed. The project handles that condition as end of the PTY stream. Other I/O errors retain their failure meaning. Stream closure still does not collect the child's exit status, so the owner must wait. Snapshot execution combines an output limit, deadline, master closure, bounded signal escalation, and direct-child reaping.

The program retains ownership of the direct child's PID until wait completes. It does not use a previously reaped PID as a safe identity for future cleanup. It also does not promise containment of deliberately detached descendants. Full service or harness supervision needs additional lifecycle and isolation mechanisms.

`curses.wrapper` initializes and restores the enclosing terminal around the frontend callback. The [Python curses reference](https://docs.python.org/3/library/curses.html#curses.wrapper) documents that cleanup arrangement. The nested interactive tests compare the actual terminal attributes before and after the frontend. They validate ordinary exit, local escape, and handled external SIGTERM paths, not cleanup after SIGKILL.

## Translation practice

Translate “show a new line” into an explicit policy. Moving downward with LF and returning to column zero with CR are separate state changes. A terminal output mode may translate a child's LF into CR-LF before the emulator receives it. State which component performs each change.

Repair “the terminal runs my command string.” In this project, the terminal directly launches an argv. If that argv launches a shell, the shell subsequently interprets command source. Terminal output parsing and shell input parsing are distinct interpreters with distinct grammars.

Repair “I read 4096 bytes, so I read 4096 characters.” Reads return byte counts. Even before considering Unicode, some bytes belong to multi-byte escape instructions and display no cells.

## Worked examples

First predict the final grid for `hello`, CR, `J`, CSI `2;1H`, `next` on a 3-by-12 screen. The first five cells contain hello. CR returns to column zero; J overwrites h. Cursor positioning selects row two, column one; next fills four cells there. The final rows begin `Jello`, `next`, and an empty row. Run the documented [snapshot command](../../projects/02_terminal/README.md) and compare.

Now consider a 2-by-4 grid receiving `abcd` followed by `e`. After d, the first row is full and wrap is pending. e advances to row two, column one and writes there. Append LF and f. LF scrolls because the cursor is already on the bottom row; it retains zero-based column one (the second column) after e. The old second row becomes the first, and f appears at column two of the new bottom row. The test asserts the exact result `e   ` and ` f  `.

For the live interactive experiment, use the project's Bash command in an ordinary terminal, type a small command, then Ctrl-]. For automated evidence, run `python3 linux/projects/02_terminal/test_terminal.py` from the workspace root. The nested keyboard fixture writes `abc` and Enter only after READY is observed, then checks the child's `GOT:abc` and the outer terminal's restoration. Waiting for READY avoids assuming the frontend was initialized merely because its process existed.

## Exercises

1. Name the program or subsystem that parses a shell pipe, echoes a typed letter, interprets cursor movement, and paints a cell.
2. Explain why replacing a PTY with two pipes is insufficient for the tested terminal flags/session properties.
3. Trace `abc`, CR, X, LF, Y on a 3-by-6 grid, giving both rows and final cursor coordinates.
4. Trace `abcd`, CR, Z on a 2-by-4 grid. Does the pending wrap create a second row?
5. Divide `ESC [ 2 ; 3 H X` at every byte boundary. State the invariant a correct incremental parser must preserve.
6. Explain why an OSC request with ten million content bytes need not consume ten million bytes of parser memory here. What costs still remain?
7. Why does CSI `2J` not imply that the next character is written at the top-left?
8. Trace Ctrl-C through both terminals and identify the condition under which it becomes a signal. How does that differ from signaling the emulator PID?
9. A nonblocking write accepts three bytes from a nine-byte queue. Describe the exact next queue and why retrying all nine would be wrong.
10. The PTY reports EOF, but the child has not yet been waited for. Which obligation remains? Why is an old PID dangerous after it has been reaped?
11. The byte parser stays bounded and all grid tests pass. Does that prove a child is confined, Unicode is correct, or Bash job control exists?
12. Design a test for resizing and one for forced termination. State what the current automated evidence does and does not cover.

## Worked solutions

1. The shell parses its pipe operator. The kernel line discipline can echo a letter. The emulator's escape parser interprets movement. The frontend paints the resulting cell. Echo could instead be handled by an application in another mode, so state the configuration.
2. Pipes do not supply terminal attributes, terminal window size, a controlling-terminal association, or foreground-group signal semantics. The PTY fixture explicitly observes those properties rather than inferring them from byte transfer.
3. After abc, column is three internally. CR sets column zero; X overwrites a and advances to one. LF advances to row one without resetting column. Y writes at internal row one, column one and advances to two. Rows are `Xbc   `, ` Y    `, and blank. Final cursor is zero-based (1,2).
4. After d, wrap is pending at column three. CR cancels pending wrap and sets column zero. Z overwrites a. Rows are `Zbcd` and blank; cursor is (0,1). Wrap occurs on a subsequent printable character only when still pending.
5. After each prefix, cells/cursor plus retained parser state must represent exactly that consumed prefix. Continuing with the suffix must yield X at internal (1,2), then cursor (1,3), regardless of the read partition. The test compares every one-cut partition; that finite control complements the state-machine reasoning.
6. OSC content is discarded incrementally, retaining only whether an ESC might begin the terminator. It still costs input bandwidth, CPU, and time. Snapshot mode additionally bounds total output and elapsed time; interactive mode is not an unlimited-work containment guarantee.
7. Erasure changes cells, not coordinates. If the cursor was at (1,2), the next printable character appears there unless another control moves it. To erase and home, issue both operations.
8. Outer raw mode lets byte three reach the frontend. It writes the byte to the inner master. Inner ISIG plus the configured interrupt character generates SIGINT for the foreground process group. Signaling the emulator PID targets another process and does not reproduce that line-discipline decision.
9. Remove the first three bytes and retain the remaining six in original order. Resending the full queue would duplicate the accepted prefix. A retry must also preserve the bytes if no progress occurred.
10. Collect the direct child's exit status and close owned descriptors as required. Before reaping, that child PID remains reserved; afterward it can eventually identify an unrelated process. Cleanup must use live ownership, not stale numeric identity.
11. None follows. Resource bounds on one parser do not enforce filesystem/network isolation. The model intentionally ignores non-ASCII bytes. Job control belongs to shell/session management and is outside the small shell's current feature set.
12. A resize test should change actual PTY window size, observe child size and SIGWINCH behavior, and verify the frontend grid policy. Current tests verify initial size and model resize, not all live-resize timing. A forced-termination test should distinguish caught exceptions, external SIGTERM, and SIGKILL; current nested tests verify ordinary interactive return, Ctrl-C delivered to the child, local escape, and external SIGTERM restoration. Python finally blocks cannot guarantee restoration after SIGKILL.

## Checkpoint

Draw the two-terminal interactive setup and identify every byte interpreter, descriptor owner, state machine, and signal target. Reproduce the project tests, alter a grid example and predict it, then add one supported control with an independent hand-derived test. Explain why this is a working small terminal and why it remains an intentionally incomplete compatibility implementation.

[Project and execution guide](../../projects/02_terminal/README.md) · [Linux map](../../COURSE_MAP.md) · [Harness connection](../../../harness/COURSE_MAP.md)
