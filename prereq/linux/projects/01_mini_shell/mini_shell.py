"""A small foreground shell for learning argv, pipes, and child ownership.

This language is deliberately smaller than Bash. See README.md for its grammar.
It runs commands with the user's privileges; it is not a security sandbox.
"""

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import os
import signal
import subprocess
import sys
import threading
import time


class SyntaxIssue(ValueError):
    """The entire command is rejected before any process is launched."""


def lex(line):
    """Return (kind, text) tokens; quoting affects boundaries, never expansion."""
    if any(character in line for character in "\x00\n\r"):
        raise SyntaxIssue("NUL and embedded line endings are unsupported")
    tokens = []
    word = []
    started = False
    quote = None
    index = 0
    while index < len(line):
        character = line[index]
        if quote == "'":
            if character == "'":
                quote = None
            else:
                word.append(character)
        elif character == "\\":
            index += 1
            if index == len(line):
                raise SyntaxIssue("backslash needs a following character")
            word.append(line[index])
            started = True
        elif quote == '"':
            if character == '"':
                quote = None
            else:
                word.append(character)
        elif character in "'\"":
            quote = character
            started = True
        elif character in " \t|":
            if started:
                tokens.append(("word", "".join(word)))
                word = []
                started = False
            if character == "|":
                tokens.append(("pipe", "|"))
        elif character in ";&<>()`":
            raise SyntaxIssue(f"unsupported unquoted operator {character!r}")
        else:
            word.append(character)
            started = True
        index += 1
    if quote is not None:
        raise SyntaxIssue("unclosed quote")
    if started:
        tokens.append(("word", "".join(word)))
    return tokens


def parse(line):
    """Return a list of argv lists; no empty commands or builtin pipelines."""
    tokens = lex(line)
    if not tokens:
        return []
    pipeline = []
    argv = []
    for kind, text in tokens:
        if kind == "word":
            argv.append(text)
        else:
            if not argv:
                raise SyntaxIssue("pipe needs a command on each side")
            pipeline.append(argv)
            argv = []
    if not argv:
        raise SyntaxIssue("pipe needs a command on each side")
    pipeline.append(argv)
    if any(not command[0] for command in pipeline):
        raise SyntaxIssue("command name cannot be empty")
    if len(pipeline) > 1 and any(command[0] in ("cd", "exit") for command in pipeline):
        raise SyntaxIssue("cd and exit must be standalone commands")
    return pipeline


def shell_status(returncode):
    """Translate a POSIX Popen signal result into this shell's 128+signal rule."""
    return returncode if returncode >= 0 else 128 - returncode


def stop_and_reap(children):
    """Stop and wait for our direct children after launch failure/interruption.

    A single grace deadline is shared by all children. This is not descendant
    or job-control management: child-created processes are outside this scope.
    """
    for child in children:
        if child.poll() is None:
            try:
                child.terminate()
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + 0.5
    for child in children:
        try:
            child.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            try:
                child.kill()
            except ProcessLookupError:
                pass
            child.wait()


@contextmanager
def defer_sigint_until_registered():
    """Delay parent SIGINT during spawn and registration, without a signal mask.

    A caught handler resets on child exec; a blocked signal mask would instead
    be inherited. Preserve an already ignored SIGINT rather than changing the
    child's inherited ignored disposition. Replay one pending signal only after
    the body has recorded the child and pipe handle (or handled launch failure).
    The caller must run in Python's main thread, where handlers can be changed.
    """
    previous_handler = signal.getsignal(signal.SIGINT)
    if previous_handler == signal.SIG_IGN:
        yield
        return
    interrupted = False

    def remember_interrupt(signum, frame):
        nonlocal interrupted
        interrupted = True

    signal.signal(signal.SIGINT, remember_interrupt)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        if interrupted:
            signal.raise_signal(signal.SIGINT)


@dataclass(frozen=True)
class Outcome:
    status: int
    exit_requested: bool = False


class Shell:
    """State belongs to this shell process, including its real current directory."""

    def __init__(self, diagnostic=None, child_stdin=None):
        self.last_status = 0
        self.diagnostic = sys.stderr if diagnostic is None else diagnostic
        self.child_stdin = child_stdin
        self.last_children = []

    def error(self, message):
        print("mini-shell: " + message, file=self.diagnostic)

    def run_line(self, line):
        if threading.current_thread() is not threading.main_thread():
            self.error("run_line requires Python's main thread")
            self.last_status = 2
            return Outcome(2)
        self.last_children = []
        try:
            pipeline = parse(line)
        except SyntaxIssue as error:
            self.error(str(error))
            self.last_status = 2
            return Outcome(2)
        if not pipeline:
            return Outcome(self.last_status)
        argv = pipeline[0]
        if argv[0] == "exit":
            text = argv[1] if len(argv) == 2 else ""
            canonical = text.lstrip("0") or "0"
            if len(argv) > 2 or (len(argv) == 2 and
                                (not text.isascii() or not text.isdigit()
                                 or len(canonical) > 3 or int(canonical) > 255)):
                self.error("exit expects no argument or one decimal status from 0 to 255")
                self.last_status = 2
                return Outcome(2)
            status = self.last_status if len(argv) == 1 else int(canonical)
            return Outcome(status, exit_requested=True)
        if argv[0] == "cd":
            if len(argv) > 2:
                self.error("cd expects zero or one directory argument")
                status = 2
            else:
                destination = os.environ.get("HOME") if len(argv) == 1 else argv[1]
                if destination is None:
                    self.error("cd: HOME is unset")
                    status = 1
                else:
                    try:
                        os.chdir(destination)
                        status = 0
                    except OSError:
                        self.error(f"cd: cannot enter {destination!r}")
                        status = 1
            self.last_status = status
            return Outcome(status)
        status = self.execute(pipeline)
        self.last_status = status
        return Outcome(status)

    def execute(self, pipeline):
        """Launch every stage before waiting; close each parent pipe copy promptly."""
        children = self.last_children
        previous_read = None
        try:
            for index, argv in enumerate(pipeline):
                # SIGINT can arrive after OS spawn but before Popen returns.
                # Delay raising until both the child and pipe handle are owned.
                with defer_sigint_until_registered():
                    try:
                        child = subprocess.Popen(
                            argv,
                            stdin=self.child_stdin if index == 0 else previous_read,
                            stdout=subprocess.PIPE if index < len(pipeline) - 1 else None,
                            shell=False,
                            close_fds=True,
                            restore_signals=True,
                        )
                    finally:
                        # The new child duplicates its input before Popen returns.
                        # Keeping our copy would keep a reader alive unnecessarily.
                        if previous_read is not None:
                            previous_read.close()
                            previous_read = None
                    children.append(child)
                    previous_read = child.stdout
            for child in children:
                child.wait()
            return shell_status(children[-1].returncode)
        except FileNotFoundError:
            self.error(f"command not found: {argv[0]!r}")
            stop_and_reap(children)
            return 127
        except OSError:
            self.error(f"cannot execute: {argv[0]!r}")
            stop_and_reap(children)
            return 126
        except KeyboardInterrupt:
            self.error("interrupted")
            stop_and_reap(children)
            return 130
        finally:
            if previous_read is not None:
                previous_read.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", dest="command", help="run one command line, then exit")
    arguments = parser.parse_args(argv)
    interactive = arguments.command is None and sys.stdin.isatty()
    # Stdin script text is a control channel. Give external commands /dev/null
    # so they cannot consume the next command, or depend on TextIO buffering.
    script_input = arguments.command is None and not interactive
    shell = Shell(child_stdin=subprocess.DEVNULL if script_input else None)
    if arguments.command is not None:
        return shell.run_line(arguments.command).status
    while True:
        try:
            if interactive:
                print("mini$ ", end="", file=sys.stderr, flush=True)
            line = sys.stdin.readline()
        except KeyboardInterrupt:
            print(file=sys.stderr)
            shell.last_status = 130
            continue
        if line == "":
            return shell.last_status
        outcome = shell.run_line(line.removesuffix("\n"))
        if outcome.exit_requested:
            return outcome.status


if __name__ == "__main__":
    raise SystemExit(main())
