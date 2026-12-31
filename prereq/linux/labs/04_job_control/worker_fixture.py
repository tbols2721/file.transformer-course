"""Fixed owned worker program; only the staged coordinator launches these modes."""
import os
import signal
import sys
from native_support import ACTION_SECONDS, Channel, attributes, deadline, integer, tty_identity, signal_policy, ByteBudget, WORKER_LIMIT


def worker(role, mode, command_fd, event_fd):
    if role not in ('A1', 'A2', 'B1', 'X1') or mode not in ('normal', 'malformed_ready', 'missing_ready', 'ignore_term'):
        raise ValueError('unsupported fixed worker mode')
    integer(command_fd, 'internal command descriptor', 3)
    integer(event_fd, 'internal event descriptor', 3)
    channel = Channel(command_fd, event_fd,budget=ByteBudget(WORKER_LIMIT))
    try:
        boot = channel.receive(deadline(ACTION_SECONDS))
    except (EOFError, TimeoutError):
        return 0
    if boot == {'kind': 'abort'}:
        return 0
    if boot != {'kind': 'boot', 'role': role}:
        raise ValueError('internal worker BOOT gate refused')
    declared = (signal.SIGINT, signal.SIGTTIN, signal.SIGTTOU, signal.SIGTSTP,
                signal.SIGTERM, signal.SIGHUP, signal.SIGCONT)
    for signum in declared:
        signal.signal(signum, signal.SIG_DFL)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, set(declared))
    # Foreign-session X1 has no controlling terminal: do not query foreground.
    ready = {'kind': 'ready', 'role': role, 'pid': os.getpid(),
             'ppid': os.getppid(), 'pgid': os.getpgrp(), 'sid': os.getsid(0),
             'tty': tty_identity(0), 'attributes': attributes(0),
             'foreground': None if role == 'X1' else os.tcgetpgrp(0),
             'default_signals': [int(x) for x in declared if signal.getsignal(x) == signal.SIG_DFL],
             'blocked_declared_signals': [int(x) for x in declared if x in signal.pthread_sigmask(signal.SIG_BLOCK, set())],
             'ignored_signals': [int(x) for x in declared if signal.getsignal(x) == signal.SIG_IGN]}
    if mode == 'malformed_ready':
        ready['role'] = 'not-a-declared-role'
    if mode != 'missing_ready':
        channel.send(ready, deadline(ACTION_SECONDS))
    expected_phase = 1
    while True:
        try:
            request = channel.receive(deadline(ACTION_SECONDS))
        except (EOFError, TimeoutError):
            return 0
        if set(request) != {'phase', 'action'} or type(request['phase']) is not int or request['phase'] != expected_phase:
            raise ValueError('unexpected worker phase')
        expected_phase += 1
        action = request['action']
        if action in ('abort', 'exit'):
            channel.send({'kind': 'done', 'role': role, 'phase': request['phase'], 'action': action, 'bytes_hex': ''}, deadline(ACTION_SECONDS))
            return 0
        if action not in ('alive', 'read', 'write', 'ignore_term'):
            raise ValueError('unsupported worker action')
        channel.send({'kind': 'action', 'role': role, 'phase': request['phase'], 'action': action}, deadline(ACTION_SECONDS))
        data = b''
        if action == 'ignore_term':
            if mode != 'ignore_term':
                raise ValueError('TERM control outside fixed declared mode')
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            if signal.getsignal(signal.SIGTERM) != signal.SIG_IGN:
                raise RuntimeError('TERM ignore policy read-back failed')
        if action == 'read':
            channel.budget.permit(1)
            data = os.read(0, 1)
            channel.budget.charge(len(data))
        elif action == 'write':
            channel.budget.permit(1)
            written=os.write(1,b'W');channel.budget.charge(written)
            if written != 1:
                raise RuntimeError('short fixed tty write')
            data = b'W'
        done = {'kind': 'done', 'role': role, 'phase': request['phase'], 'action': action, 'bytes_hex': data.hex()}
        if action == 'ignore_term':
            done['signal_policy'] = signal_policy()
        channel.send(done, deadline(ACTION_SECONDS))


if __name__ == '__main__':
    status = 2
    try:
        if len(sys.argv) != 5:
            raise ValueError('internal fixed worker arguments required')
        status = worker(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    finally:
        # This program does not run parent cleanup handlers after completion.
        os._exit(status)
