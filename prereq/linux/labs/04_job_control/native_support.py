"""Bounded internal channels and owned identity primitives; no import-time probes."""
import contextlib
import base64
import hashlib
import zlib
import ctypes
import errno
import json
import os
from pathlib import Path
import select
import signal
import stat
import termios
import time

# Fixed process observation budgets include both ends and repeated wire hops.
# 4096+7168+7168+3*2048 == 24576; no borrowing or reset within a fixture.
CALLER_LIMIT=4096
SUPERVISOR_LIMIT=7168
COORDINATOR_LIMIT=7168
WORKER_LIMIT=2048
RESULT_CHUNK_SIZE = 960
FRAME_LIMIT = 1024
OBSERVED_LIMIT = 24576
DECODED_LIMIT = 16384
ENCODED_LIMIT = 16384
SETUP_SECONDS = 3.0
ACTION_SECONDS = 5.0
GRACE_SECONDS = 0.5
SUPERVISOR_SECONDS = 15.0
FIXTURE_IDS = (
    'identity_and_handoff', 'interrupt_foreground_A', 'interrupt_foreground_B',
    'interrupt_byte_control', 'background_read_stop_resume',
    'foreground_read_control', 'background_write_allowed',
    'background_write_stop_resume', 'handoff_rejection',
)
FAULT_IDS = (
    'after_pty', 'after_spawn', 'malformed_ready', 'missing_ready',
    'coordinator_error', 'coordinator_death',
    'ignore_term', 'action_timeout', 'lost_membership',
)
ENV = {'PATH': '/usr/bin:/bin', 'LC_ALL': 'C', 'PYTHONHASHSEED': '0'}


def integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(name + ' must be a plain integer >= ' + str(minimum))
    return value


def deadline(seconds):
    return time.monotonic() + seconds


def remaining(end):
    value = end - time.monotonic()
    if value <= 0:
        raise TimeoutError('fixed fixture phase threshold exceeded')
    return value


def acquire_register(factory, register):
    """Defer parent SIGINT until every acquired reference/handle is registered."""
    previous=signal.getsignal(signal.SIGINT);pending=False
    def remember(signum,frame):
        nonlocal pending
        pending=True
    if previous!=signal.SIG_IGN:signal.signal(signal.SIGINT,remember)
    try:
        value=factory();register(value);return value
    finally:
        if previous!=signal.SIG_IGN:signal.signal(signal.SIGINT,previous)
        if pending:signal.raise_signal(signal.SIGINT)


def wire_equal(a,b):
    if type(a)is not type(b):return False
    if type(a)is dict:return a.keys()==b.keys() and all(wire_equal(a[k],b[k])for k in a)
    if type(a)is list:return len(a)==len(b)and all(wire_equal(x,y)for x,y in zip(a,b))
    return a==b


class ByteBudget:
    """One observer's actual successful I/O bytes, including evidence traffic."""
    def __init__(self, limit=OBSERVED_LIMIT, parent=None):
        self.observed = 0
        self.limit = limit
        self.parent = parent

    def permit(self, count):
        if count > self.limit - self.observed:
            raise ValueError('observer total byte limit exceeded')
        if self.parent is not None:self.parent.permit(count)

    def available(self):
        local=self.limit-self.observed
        return min(local,self.parent.available())if self.parent is not None else local

    def charge(self, count):
        self.observed += count
        if self.parent is not None:self.parent.charge(count)
        if self.observed > self.limit:raise ValueError('observer total byte limit exceeded')


class Descriptors:
    """Remove-before-close; every remaining reference attempted after one error."""
    def __init__(self,limit=OBSERVED_LIMIT):
        self.budget = ByteBudget(limit)
        self.owned = set()
        self.acquired = []
        self.attempted = []

    def add(self, fd):
        integer(fd, 'descriptor')
        if fd in self.owned:
            raise RuntimeError('already owned descriptor')
        self.owned.add(fd)
        self.acquired.append(fd)
        return fd

    def pipe(self):
        return acquire_register(os.pipe,lambda pair:[self.add(fd)for fd in pair])

    def acquire(self,factory):
        return acquire_register(factory,self.add)

    def close(self, fd):
        if fd not in self.owned:
            return
        self.owned.remove(fd)
        self.attempted.append(fd)
        os.close(fd)

    def finish(self):
        errors = []
        for fd in sorted(self.owned):
            try:
                self.close(fd)
            except BaseException as error:
                errors.append(error)
        if errors:
            first = errors[0]
            for error in errors[1:]:
                first.add_note('additional close failure: ' + repr(error))
            raise first

    def record(self):
        return {'acquired_count': len(self.acquired),
                'close_attempt_count': len(self.attempted),
                'remaining_count': len(self.owned)}



def budgeted_read(fd,count,budget):
    count=min(count,budget.available())
    if count<=0:raise ValueError('data read allowance exhausted')
    data=os.read(fd,count)
    budget.charge(len(data))
    return data

def strict_json(data):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('duplicate internal JSON key')
            result[key] = value
        return result
    def constant(value):
        raise ValueError('nonfinite internal JSON')
    return json.loads(data, object_pairs_hook=pairs, parse_constant=constant)



def pack_record(value):
    raw=json.dumps(value,separators=(',',':'),allow_nan=False).encode()
    if len(raw)>DECODED_LIMIT:raise ValueError('decoded evidence limit exceeded')
    return base64.b64encode(zlib.compress(raw,9)).decode('ascii')


def record_encoding(value):
    raw=json.dumps(value,separators=(',',':'),allow_nan=False).encode()
    return {'codec':'zlib-base64-v1','decoded_length':len(raw),'decoded_sha256':hashlib.sha256(raw).hexdigest()}


def unpack_record(text,encoding=None):
    if encoding is not None:
        if type(encoding)is not dict or set(encoding)!={'codec','decoded_length','decoded_sha256'} or encoding['codec']!='zlib-base64-v1' or type(encoding['decoded_length'])is not int or not 1<=encoding['decoded_length']<=DECODED_LIMIT or type(encoding['decoded_sha256'])is not str or len(encoding['decoded_sha256'])!=64 or any(c not in '0123456789abcdef'for c in encoding['decoded_sha256']):raise ValueError('evidence codec metadata mismatch')
    encoded=base64.b64decode(text,validate=True)
    decoder=zlib.decompressobj()
    raw=decoder.decompress(encoded,DECODED_LIMIT+1)
    if len(raw)>DECODED_LIMIT or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:raise ValueError('compressed evidence shape/limit mismatch')
    if encoding is not None and(len(raw)!=encoding['decoded_length']or hashlib.sha256(raw).hexdigest()!=encoding['decoded_sha256']):raise ValueError('decoded evidence length/hash mismatch')
    return strict_json(raw)

def signal_policy():
    declared = (signal.SIGINT, signal.SIGTTIN, signal.SIGTTOU, signal.SIGTSTP,
                signal.SIGTERM, signal.SIGHUP, signal.SIGCONT)
    blocked = signal.pthread_sigmask(signal.SIG_BLOCK, set())
    return {'default': [int(x) for x in declared if signal.getsignal(x) == signal.SIG_DFL],
            'ignored': [int(x) for x in declared if signal.getsignal(x) == signal.SIG_IGN],
            'handled': [int(x) for x in declared if callable(signal.getsignal(x))],
            'blocked': [int(x) for x in declared if x in blocked]}


class Channel:
    """Newline-delimited bounded JSON; each OS read can end within a frame."""
    def __init__(self, read_fd=None, write_fd=None, limit=OBSERVED_LIMIT, budget=None, read_limit=OBSERVED_LIMIT, write_limit=OBSERVED_LIMIT):
        self.budget = budget if budget is not None else ByteBudget()
        self.read_observed=0;self.write_observed=0
        self.read_limit=read_limit;self.write_limit=write_limit
        self.read_fd = read_fd
        self.write_fd = write_fd
        self.buffer = bytearray()
        self.observed = 0
        self.limit = limit
        for fd in (read_fd, write_fd):
            if fd is not None:
                os.set_blocking(fd, False)

    def send(self, value, end):
        payload = json.dumps(value, separators=(',', ':'), allow_nan=False).encode() + b'\n'
        if len(payload) > FRAME_LIMIT:
            raise ValueError('control frame too large')
        if len(payload)>self.write_limit-self.write_observed:raise ValueError('directed control write limit exceeded')
        self.budget.permit(len(payload))
        if self.observed + len(payload) > self.limit:
            raise ValueError('control channel total limit exceeded')
        sent = 0
        while sent < len(payload):
            select.select([], [self.write_fd], [], remaining(end))
            try:
                count = os.write(self.write_fd, payload[sent:])
            except BlockingIOError:
                continue
            if count <= 0:
                raise RuntimeError('control write made no progress')
            self.write_observed += count
            self.observed += count
            self.budget.charge(count)
            sent += count

    def receive(self, end):
        while b'\n' not in self.buffer:
            select.select([self.read_fd], [], [], remaining(end))
            try:
                available=min(FRAME_LIMIT+1,self.read_limit-self.read_observed,self.limit-self.observed,self.budget.available())
                if available<=0:raise ValueError('control read allowance exhausted')
                data = os.read(self.read_fd, available)
            except BlockingIOError:
                continue
            if not data:
                if self.buffer:
                    raise ValueError('incomplete control frame at EOF')
                raise EOFError('control EOF')
            self.read_observed += len(data)
            self.observed += len(data)
            self.budget.charge(len(data))
            if self.read_observed>self.read_limit:raise ValueError('directed control read limit exceeded')
            if self.observed > self.limit:
                raise ValueError('control channel total limit exceeded')
            self.buffer.extend(data)
            if b'\n' not in self.buffer and len(self.buffer) >= FRAME_LIMIT:
                raise ValueError('control frame too large')
        line, _, tail = self.buffer.partition(b'\n')
        if len(line) + 1 > FRAME_LIMIT:
            raise ValueError('control frame too large')
        self.buffer[:] = tail
        value = strict_json(line)
        if type(value) is not dict:
            raise ValueError('control message must be an object')
        return value


def process_stat(pid):
    """Read only a declared child/caller's Linux identity metadata."""
    integer(pid, 'owned PID', 1)
    raw = Path('/proc/' + str(pid) + '/stat').read_text()
    close = raw.rfind(')')
    if close < 0 or int(raw.split(' ', 1)[0]) != pid:
        raise ValueError('malformed owned proc stat')
    fields = raw[close + 2:].split()
    if len(fields) < 20:
        raise ValueError('short owned proc stat')
    return {'pid': pid, 'state': fields[0], 'ppid': int(fields[1]),
            'pgid': int(fields[2]), 'sid': int(fields[3]),
            'tty_nr': int(fields[4]), 'tpgid': int(fields[5]),
            'starttime': int(fields[19])}


def direct_children():
    """Optional hints only; never a complete running-child inventory. Only isolated supervisor calls this."""
    own = os.getpid()
    text = Path('/proc/self/task/' + str(own) + '/children').read_text()
    children = [int(value) for value in text.split()]
    for pid in children:
        if process_stat(pid)['ppid'] != own:
            raise RuntimeError('adopted child parent changed')
        # This raises if the current process has lost exclusive wait ownership.
        os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
    return children


def enable_subreaper():
    if signal.getsignal(signal.SIGCHLD) != signal.SIG_DFL:
        raise ValueError('default SIGCHLD and exclusive ownership required')
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong,
                          ctypes.c_ulong, ctypes.c_ulong]
    libc.prctl.restype = ctypes.c_int
    if libc.prctl(36, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), 'cannot enable owned supervisor subreaper')
    value = ctypes.c_int()
    # PR_GET_CHILD_SUBREAPER needs a pointer; call via a separately typed symbol.
    get = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                         ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, use_errno=True)(('prctl', libc))
    if get(37, ctypes.byref(value), 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), 'cannot read owned supervisor subreaper')
    if value.value != 1:
        raise RuntimeError('subreaper read-back failed')


def pin_child(pid, descriptors, expected_parent):
    before = process_stat(pid)
    if before['ppid'] != expected_parent:
        raise RuntimeError('declared child parent mismatch')
    fd = descriptors.acquire(lambda:os.pidfd_open(pid, 0))
    after = process_stat(pid)
    if (before['pid'], before['starttime'], before['ppid']) != (after['pid'], after['starttime'], after['ppid']):
        raise RuntimeError('identity changed across pin acquisition')
    return fd, after


def send_owned(pidfd, signum):
    integer(pidfd, 'owned pidfd')
    try:
        signal.pidfd_send_signal(pidfd, signum, None, 0)
    except ProcessLookupError:
        # The pinned process has terminated; never retry using its numeric PID.
        pass


def wait_event(pid, kinds, end):
    while True:
        observed = os.waitid(os.P_PID, pid, kinds | os.WNOHANG | os.WNOWAIT)
        if observed is not None:
            record = {'pid': observed.si_pid, 'code': observed.si_code,
                      'status': observed.si_status}
            consume_kind = os.WSTOPPED if observed.si_code == os.CLD_STOPPED else os.WCONTINUED if observed.si_code == os.CLD_CONTINUED else None
            if consume_kind is not None:
                consumed = os.waitid(os.P_PID, pid, consume_kind | os.WNOHANG)
                if consumed is None or (consumed.si_pid, consumed.si_code, consumed.si_status) != (observed.si_pid, observed.si_code, observed.si_status):
                    raise RuntimeError('nonterminal wait phase changed before consumption')
            return record
        # Polling is only a progress mechanism; pass requires an actual event.
        select.select([], [], [], min(0.01, remaining(end)))


@contextlib.contextmanager
def handoff_mask():
    old = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTTOU})
    try:
        yield
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, old)


def attributes(fd):
    values = termios.tcgetattr(fd)
    return {'iflag': values[0], 'oflag': values[1], 'cflag': values[2],
            'lflag': values[3], 'ispeed': values[4], 'ospeed': values[5],
            'cc': [item if type(item) is int else item[0] for item in values[6]]}


def configure(fd, isig=True, tostop=False):
    saved = termios.tcgetattr(fd)
    values = list(saved)
    values[6] = list(saved[6])
    for name in ('IGNBRK', 'BRKINT', 'PARMRK', 'ISTRIP', 'INLCR', 'IGNCR',
                 'ICRNL', 'IXON', 'IXOFF', 'IXANY'):
        values[0] &= ~getattr(termios, name)
    values[1] &= ~termios.OPOST
    values[2] &= ~(termios.CSIZE | termios.PARENB)
    values[2] |= termios.CS8
    values[3] &= ~(termios.ECHO | termios.ECHONL | termios.ICANON |
                   termios.IEXTEN | termios.ISIG | termios.TOSTOP)
    values[3] |= termios.NOFLSH
    if isig:
        values[3] |= termios.ISIG
    if tostop:
        values[3] |= termios.TOSTOP
    values[6][termios.VINTR] = b'\x03'
    values[6][termios.VMIN] = 1
    values[6][termios.VTIME] = 0
    termios.tcsetattr(fd, termios.TCSANOW, values)
    result = attributes(fd)
    for index, key in enumerate(('iflag', 'oflag', 'cflag', 'lflag', 'ispeed', 'ospeed')):
        if result[key] != values[index]:
            raise RuntimeError('terminal attribute read-back mismatch: ' + key)
    if result['cc'][termios.VINTR] != 3 or result['cc'][termios.VMIN] != 1 or result['cc'][termios.VTIME] != 0:
        raise RuntimeError('terminal control byte mismatch')
    return saved, result


def tty_identity(fd):
    info = os.fstat(fd)
    if not stat.S_ISCHR(info.st_mode) or not os.isatty(fd):
        raise ValueError('owned endpoint is not a terminal character device')
    return {'rdev': info.st_rdev, 'name': os.ttyname(fd)}
