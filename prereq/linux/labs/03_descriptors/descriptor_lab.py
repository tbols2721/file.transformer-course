"""Linux-only, single-threaded owned-file/child probes with explicit observations."""
from contextlib import contextmanager
import errno
import fcntl
import json
import os
from pathlib import Path
import selectors
import signal
import subprocess
import sys
import tempfile
import time

BASE = Path(__file__).resolve().parent
ENV = {"PATH": "/usr/bin:/bin", "LC_ALL": "C"}
DATA = b"ABCDEF"


@contextmanager
def descriptors():
    owned = set()
    def close(fd):
        if fd in owned:
            owned.remove(fd)  # do not retry a close after an error; descriptor numbers can be reused
            os.close(fd)
    try:
        yield owned, close
    finally:
        first_error = None
        for fd in list(owned):
            try:
                close(fd)
            except OSError as error:
                if first_error is None:
                    first_error = error
        if first_error is not None:
            raise first_error


def offset_probe(directory):
    path = Path(directory) / "offset.bin"
    path.write_bytes(DATA)
    with descriptors() as (owned, close):
        a = os.open(path, os.O_RDONLY); owned.add(a)
        b = os.dup(a); owned.add(b)
        c = os.open(path, os.O_RDONLY); owned.add(c)
        identity = [(os.fstat(fd).st_dev, os.fstat(fd).st_ino) for fd in (a,b,c)]
        observed = [os.read(a,2).hex(), os.read(b,2).hex(), os.read(c,2).hex()]
        offsets = [os.lseek(fd,0,os.SEEK_CUR) for fd in (a,b,c)]
        close(a)
        after_close = os.read(b,2).hex()
        end = os.read(b,1).hex()
        independent_next = os.read(c,2).hex()
        return {"same_file_identity": len(set(identity)) == 1, "reads_hex": observed,
                "offsets_after_three_reads": offsets, "duplicate_after_original_close_hex": after_close,
                "duplicate_eof_hex": end, "reopened_next_hex": independent_next}


def flags_probe(directory):
    path = Path(directory) / "flags.bin"; path.write_bytes(DATA)
    with descriptors() as (owned, close):
        a = os.open(path,os.O_RDWR); owned.add(a)
        b = os.dup(a); owned.add(b)
        c = os.open(path,os.O_RDWR); owned.add(c)
        default = [os.get_inheritable(fd) for fd in (a,b,c)]
        os.set_inheritable(a,True)
        per_descriptor = [os.get_inheritable(fd) for fd in (a,b,c)]
        fcntl.fcntl(b,fcntl.F_SETFL,fcntl.fcntl(b,fcntl.F_GETFL) | os.O_APPEND)
        shared_status = [bool(fcntl.fcntl(fd,fcntl.F_GETFL) & os.O_APPEND) for fd in (a,b,c)]
        return {"default_inheritable":default,"after_set_original_inheritable":per_descriptor,
                "append_status_after_set_duplicate":shared_status}


def read_line(fd, timeout=2):
    """One exact bounded control line; no buffering hides readiness data."""
    deadline = time.monotonic() + timeout
    value = bytearray()
    with selectors.DefaultSelector() as selector:
        selector.register(fd,selectors.EVENT_READ)
        while len(value) < 128:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not selector.select(remaining):
                raise TimeoutError("owned child acknowledgement absent")
            part = os.read(fd,1)
            if not part:
                raise RuntimeError("owned child control EOF before acknowledgement")
            value.extend(part)
            if part == b"\n":
                return bytes(value)
    raise RuntimeError("owned child control line too long")


def reap_pid(pid, timeout=2):
    deadline = time.monotonic() + timeout
    while True:
        got,status = os.waitpid(pid,os.WNOHANG)
        if got:
            return os.waitstatus_to_exitcode(status)
        if time.monotonic() >= deadline:
            raise TimeoutError("owned fork child did not exit")
        # This wait is a bounded failure safeguard; success requires waitpid's actual result.
        with selectors.DefaultSelector() as selector:
            selector.select(0.005)


def fork_probe(directory):
    if signal.getsignal(signal.SIGCHLD) != signal.SIG_DFL:
        raise ValueError("requires exclusive children and default SIGCHLD")
    path=Path(directory)/"fork.bin";path.write_bytes(DATA)
    with descriptors() as (owned,close):
        a=os.open(path,os.O_RDONLY);owned.add(a)
        read_end,write_end=os.pipe();owned.update((read_end,write_end))
        pid=os.fork()
        if pid==0:
            try:
                os.close(read_end)
                before=os.get_inheritable(a)
                os.set_inheritable(a,True)
                result={"before_inheritable":before,"child_read_hex":os.read(a,2).hex()}
                os.close(a)
                os.write(write_end,json.dumps(result).encode()+b"\n")
                os.close(write_end)
                os._exit(0)
            except BaseException:
                os._exit(3)
        reaped=False
        try:
            close(write_end)  # all parent operations after fork stay inside child cleanup ownership
            message=json.loads(read_line(read_end))
            status=reap_pid(pid);reaped=True
            return {**message,"parent_inheritable":os.get_inheritable(a),
                    "parent_offset":os.lseek(a,0,os.SEEK_CUR),"parent_next_hex":os.read(a,2).hex(),
                    "child_returncode":status,"reaped":True}
        finally:
            if not reaped:
                try:os.kill(pid,signal.SIGKILL)
                except ProcessLookupError:pass
                reap_pid(pid)


def finish_child(child, *, terminate=False):
    """Reap only our registered direct child; no process-name/group broadcasts."""
    if terminate and child.poll() is None:
        child.kill()
    try:
        return child.wait(timeout=2)
    except subprocess.TimeoutExpired:
        child.kill()
        return child.wait(timeout=2)  # can fail under kernel faults; not a hard deadline guarantee
    finally:
        for stream in (child.stdin,child.stdout,child.stderr):
            if stream is not None:
                stream.close()


def inheritance_probe(directory):
    path=Path(directory)/"exec.bin";path.write_bytes(DATA)
    observations={}
    with descriptors() as (owned,close):
        original=os.open(path,os.O_RDONLY);owned.add(original)
        fd=fcntl.fcntl(original,fcntl.F_DUPFD_CLOEXEC,64);owned.add(fd)
        close(original)
        st=os.fstat(fd)
        for name,inheritable,close_fds,passed in [
            ("noninherit_close_false",False,False,()),("inherit_close_false",True,False,()),
            ("inherit_close_true",True,True,()),("noninherit_pass_explicit",False,True,(fd,))]:
            os.lseek(fd,0,os.SEEK_SET);os.set_inheritable(fd,inheritable)
            child=subprocess.Popen([sys.executable,"-I","-B",str(BASE/"child_probe.py"),"inspect",str(fd),str(st.st_dev),str(st.st_ino)],
                env=ENV,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                close_fds=close_fds,pass_fds=passed)
            try:
                stdout,stderr=child.communicate(timeout=2)
                if child.returncode!=0 or stderr or len(stdout)>1024:
                    raise RuntimeError("owned inspect child failed its fixed protocol")
                observations[name]={**json.loads(stdout),"parent_offset":os.lseek(fd,0,os.SEEK_CUR),
                                    "parent_inheritable":os.get_inheritable(fd),"child_returncode":child.returncode,"reaped":True}
            finally:
                finish_child(child,terminate=child.poll() is None)
        return observations


def pipe_read(fd):
    try:
        value=os.read(fd,1)
        return {"state":"eof" if value==b"" else "data","bytes_hex":value.hex()}
    except BlockingIOError as error:
        if error.errno not in (errno.EAGAIN,errno.EWOULDBLOCK):raise
        return {"state":"would_block","bytes_hex":None}


def pipe_probe(*, retained=False, drain_first=True, fault=None):
    """The exact child controls writer lifetime; no delay establishes EOF."""
    if fault not in (None,"bad_command","no_ack","spawn_error"):
        raise ValueError("unknown fixed fault")
    child=None; result={}
    with descriptors() as (owned,close):
        read_end,write_end=os.pipe();owned.update((read_end,write_end))
        spare=os.dup(write_end) if retained else None
        if spare is not None:owned.add(spare)
        os.set_blocking(read_end,False)
        try:
            argv=[sys.executable,"-I","-B",str(BASE/"child_probe.py"),"withhold" if fault=="no_ack" else "writer",str(write_end)]
            if fault=="spawn_error":argv[0]=str(BASE/"does-not-exist")
            child=subprocess.Popen(argv,env=ENV,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                close_fds=True,pass_fds=(write_end,),bufsize=0)
            close(write_end)
            try:
                ready=read_line(child.stdout.fileno(),0.1 if fault=="no_ack" else 2)
                if ready!=b"written\n":raise RuntimeError("wrong owned writer readiness")
            except TimeoutError:
                if fault!="no_ack":raise
                status=finish_child(child,terminate=True)
                return {"failure":"missing_acknowledgement","child_returncode":status,"reaped":True}
            result["first_read"]=pipe_read(read_end)
            if drain_first:result["second_read"]=pipe_read(read_end)
            result["before_close"]=pipe_read(read_end) if drain_first else None
            os.write(child.stdin.fileno(),b"X" if fault=="bad_command" else b"C")
            if fault=="bad_command":
                stdout,stderr=child.communicate(timeout=2)
                return {"failure":"rejected_control","stdout_hex":stdout.hex(),"stderr_hex":stderr.hex(),
                        "child_returncode":child.returncode,"reaped":True}
            closed=read_line(child.stdout.fileno())
            if closed!=b"closed\n":raise RuntimeError("wrong owned writer close acknowledgement")
            result["after_child_close"]=pipe_read(read_end)
            if spare is not None:
                close(spare)
                result["after_spare_close"]=pipe_read(read_end)
            elif not drain_first:
                result["after_drain"]=pipe_read(read_end)
            os.write(child.stdin.fileno(),b"E")
            stdout,stderr=child.communicate(timeout=2)
            if stdout or stderr or child.returncode!=0:raise RuntimeError("owned writer exit protocol failed")
            result.update({"ready":"written","closed":"closed","child_returncode":0,"reaped":True})
            return result
        except FileNotFoundError:
            if fault!="spawn_error":raise
            return {"failure":"spawn_error","child_launched":False}
        finally:
            if child is not None:finish_child(child,terminate=child.poll() is None)


def bash_probe(directory):
    result=subprocess.run(["/bin/bash","--noprofile","--norc",str(BASE/"bash_fixtures.sh")],
        cwd=directory,env=ENV,stdin=subprocess.DEVNULL,capture_output=True,timeout=3)
    return {"returncode":result.returncode,"stdout_hex":result.stdout.hex(),"stderr_hex":result.stderr.hex()}


def run_all():
    if sys.platform!="linux":raise ValueError("this scoped lab requires Linux")
    with tempfile.TemporaryDirectory(prefix="linux015-owned-") as directory:
        return {"offsets":offset_probe(directory),"flags":flags_probe(directory),"fork":fork_probe(directory),
            "exec":inheritance_probe(directory),"pipe_drained":pipe_probe(),
            "pipe_retained":pipe_probe(retained=True),"pipe_buffered":pipe_probe(drain_first=False),
            "bad_control":pipe_probe(fault="bad_command"),"missing_ack":pipe_probe(fault="no_ack"),
            "spawn_failure":pipe_probe(fault="spawn_error"),"bash":bash_probe(directory)}


if __name__=="__main__":
    print(json.dumps(run_all(),indent=2,sort_keys=True))
