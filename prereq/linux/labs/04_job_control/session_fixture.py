"""Owned finite fixture family. Importing this module launches no process."""
import errno
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import termios
import time
import threading

from native_support import (ACTION_SECONDS, Channel, Descriptors, ENV, FIXTURE_IDS,
    GRACE_SECONDS, OBSERVED_LIMIT, SETUP_SECONDS, SUPERVISOR_SECONDS,
    attributes, configure, deadline, direct_children, enable_subreaper,
    handoff_mask, pin_child, process_stat, remaining, send_owned, tty_identity,
    wait_event, signal_policy, strict_json, ByteBudget, CALLER_LIMIT, SUPERVISOR_LIMIT, COORDINATOR_LIMIT, WORKER_LIMIT, wire_equal, acquire_register, pack_record, unpack_record, record_encoding, budgeted_read, RESULT_CHUNK_SIZE, ENCODED_LIMIT)

BASE = Path(__file__).resolve().parent
FAULTS = ('after_pty', 'after_spawn', 'malformed_ready', 'missing_ready',
          'coordinator_error', 'coordinator_death',
          'ignore_term', 'action_timeout', 'lost_membership',
          'pin_caller', 'pin_supervisor', 'pin_coordinator',
          'death_before_ack','registration_refusal','stopped_coordinator_death','partial_result')


def error_record(error):
    return {'type': type(error).__name__, 'errno': getattr(error, 'errno', None),
            'message': str(error), 'notes': list(getattr(error, '__notes__', []))}


def unread_buffer(child):
    """Exact already-read, undispatched channel bytes; no reconstruction."""
    return child.channel.buffer.hex() if child is not None else ''


def boot(channel, role):
    try:
        message = channel.receive(deadline(SETUP_SECONDS))
    except (EOFError, TimeoutError):
        return False
    if wire_equal(message,{'kind': 'abort'}):
        return False
    if not wire_equal(message,{'kind': 'boot', 'role': role}):
        raise ValueError('owned bootstrap gate rejected')
    return True


def deferred_spawn(factory, register):
    """No signal mask inherited: catch parent INT until handle registration."""
    return acquire_register(factory,register)


class Child:
    def __init__(self, role, descriptors):
        self.role = role
        self.descriptors = descriptors
        self.command_read, self.command_write = descriptors.pipe()
        self.event_read, self.event_write = descriptors.pipe()
        self.channel = Channel(self.event_read, self.command_write, budget=descriptors.budget)
        self.process = None
        self.pidfd = None
        self.identity = None
        self.ready = None
        self.phase = 0
        self.collected = None
        self.exit_requested = False
        self.run_released = False

    def launch(self, script, arguments, stdin, stdout, session=False, group=None):
        kwargs = {'stdin': stdin, 'stdout': stdout, 'stderr': subprocess.DEVNULL,
                  'shell': False, 'close_fds': True,
                  'pass_fds': (self.command_read, self.event_write), 'env': ENV}
        if session:
            kwargs['start_new_session'] = True
            # New session leader must not also receive process_group=0.
        elif group is not None:
            kwargs['process_group'] = group
        argv = [sys.executable, '-B', str(script), *arguments,
                str(self.command_read), str(self.event_write)]
        deferred_spawn(lambda: subprocess.Popen(argv, **kwargs),
                       lambda child: setattr(self, 'process', child))
        self.descriptors.close(self.command_read)
        self.descriptors.close(self.event_write)

    def pin(self, inject=False):
        if inject:
            raise OSError(errno.EIO, 'fixed post-spawn pidfd acquisition failure')
        self.pidfd, self.identity = pin_child(self.process.pid, self.descriptors, os.getpid())

    def start(self, role=None):
        if self.pidfd is None:
            raise RuntimeError('refusing BOOT without pinned identity')
        self.channel.send({'kind': 'boot', 'role': role or self.role}, deadline(SETUP_SECONDS))

    def action(self, action):
        self.phase += 1
        self.channel.send({'phase': self.phase, 'action': action}, deadline(ACTION_SECONDS))
        value = self.channel.receive(deadline(ACTION_SECONDS))
        kind = 'done' if action in ('exit', 'abort') else 'action'
        expected = {'kind': kind, 'role': self.role, 'phase': self.phase, 'action': action}
        if kind == 'done':
            expected['bytes_hex'] = ''
        if not wire_equal(value,expected):
            raise ValueError('fixed worker action acknowledgement mismatch')
        if action in ('exit', 'abort'):
            self.exit_requested = True
        return value

    def done(self, action, expected_hex):
        value = self.channel.receive(deadline(ACTION_SECONDS))
        expected = {'kind': 'done', 'role': self.role, 'phase': self.phase,
                    'action': action, 'bytes_hex': expected_hex}
        if action == 'ignore_term':
            expected['signal_policy'] = {'default':[2,21,22,20,1,18], 'ignored':[15], 'handled':[], 'blocked':[]}
        if not wire_equal(value,expected):
            raise ValueError('fixed worker data acknowledgement mismatch')
        return value

    def collect(self, end):
        if self.process is None or self.collected is not None:
            return self.collected
        event = wait_event(self.process.pid, os.WEXITED, end)
        pid, status = os.waitpid(self.process.pid, 0)
        if pid != self.process.pid:
            raise RuntimeError('collected wrong child')
        self.process.returncode = os.waitstatus_to_exitcode(status)
        self.collected = {'pid': pid, 'returncode': self.process.returncode, 'event': event}
        try:
            os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
            self.collected['echild_after_collection'] = True
        else:
            raise RuntimeError('child remained waitable after collection')
        return self.collected

    def cleanup(self):
        if self.process is None or self.collected is not None:
            return
        observed = os.waitid(os.P_PID, self.process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        if observed is not None or self.exit_requested:
            self.collect(deadline(ACTION_SECONDS))
            return
        # Abort, writer release and collection remain independent attempts.
        if self.pidfd is None or self.role in ('A1','A2','B1','X1') and not self.run_released:
            errors=[]
            try:
                if self.pidfd is None:self.channel.send({'kind':'abort'},deadline(SETUP_SECONDS))
                elif self.ready is not None:self.action('abort')
            except BaseException as error:errors.append(error)
            try:self.descriptors.close(self.command_write)
            except BaseException as error:errors.append(error)
            try:self.collect(deadline(ACTION_SECONDS+SETUP_SECONDS))
            except BaseException as error:errors.append(error)
            if errors:
                first=errors[0]
                for error in errors[1:]:first.add_note('additional cooperative cleanup failure: '+repr(error))
                raise first
            return
        # Every signal uses the pinned identity, never a recycled integer.
        send_owned(self.pidfd, signal.SIGCONT)
        send_owned(self.pidfd, signal.SIGTERM)
        try:
            self.collect(deadline(GRACE_SECONDS))
        except TimeoutError:
            send_owned(self.pidfd, signal.SIGKILL)
            # Final kernel collection is not a hard realtime promise.
            self.collect(deadline(ACTION_SECONDS))


def close_except(descriptors, retained):
    errors = []
    for fd in sorted(descriptors.owned - set(retained)):
        try:
            descriptors.close(fd)
        except BaseException as error:
            errors.append(error)
    if errors:
        first = errors[0]
        for error in errors[1:]:
            first.add_note('additional close failure: ' + repr(error))
        raise first


def coordinator(case, fault, command_fd, event_fd):
    d = Descriptors(COORDINATOR_LIMIT)
    d.add(command_fd); d.add(event_fd)
    owner = Channel(command_fd, event_fd, budget=d.budget)
    pty_budget=d.budget
    if not boot(owner, 'coordinator'):
        d.finish()
        return 0
    declared = (signal.SIGINT,signal.SIGTTIN,signal.SIGTTOU,signal.SIGTSTP,signal.SIGTERM,signal.SIGHUP,signal.SIGCONT)
    for sig in declared:signal.signal(sig,signal.SIG_IGN if sig == signal.SIGHUP else signal.SIG_DFL)
    signal.pthread_sigmask(signal.SIG_UNBLOCK,set(declared))
    children = []
    result = {'case': case, 'fault': fault, 'coordinator': None, 'attributes': None,
              'signal_policy': signal_policy(), 'ready': [], 'events': [], 'failure': None, 'cleanup_errors': [],
              'workers': [], 'descriptor_cleanup': None, 'observed_bytes': 0}
    master = slave = saved = None
    def emit(event):
        result['events'].append(event)
        owner.send({'kind': 'observation', 'event': event}, deadline(ACTION_SECONDS))
    def spawn(role, group=0, foreign=False):
        child = Child(role, d)
        children.append(child)
        mode = fault if fault in ('malformed_ready', 'missing_ready', 'ignore_term') and role == 'B1' else 'normal'
        child.launch(BASE/'worker_fixture.py', [role, mode], slave, slave,
                     session=foreign, group=None if foreign else group)
        if fault == 'after_spawn':
            raise OSError(errno.EIO, 'fixed failure after successful worker spawn')
        child.pin(inject=fault == 'pin_coordinator')
        child.start()
        child.ready = child.channel.receive(deadline(SETUP_SECONDS))
        if set(child.ready) != {'kind','role','pid','ppid','pgid','sid','tty','attributes','foreground','default_signals','blocked_declared_signals','ignored_signals'}:
            raise ValueError('worker READY schema mismatch')
        if child.ready['kind'] != 'ready' or child.ready['role'] != role or child.ready['pid'] != child.process.pid:
            raise ValueError('worker READY identity mismatch')
        actual = process_stat(child.process.pid)
        expected_sid = child.process.pid if foreign else os.getsid(0)
        expected_group = child.process.pid if foreign or group == 0 else group
        if actual['ppid'] != os.getpid() or actual['sid'] != expected_sid or actual['pgid'] != expected_group:
            raise RuntimeError('worker group/session/parent mismatch')
        for key in ('ppid','pgid','sid'):
            if type(child.ready[key]) is not int or child.ready[key] != actual[key]:
                raise ValueError('worker READY differs from real identity')
        if child.ready['tty'] != tty_identity(slave) or child.ready['attributes'] != result['attributes']:
            raise ValueError('worker terminal identity/attributes mismatch')
        expected_signals = [int(x) for x in (signal.SIGINT,signal.SIGTTIN,signal.SIGTTOU,signal.SIGTSTP,signal.SIGTERM,signal.SIGHUP,signal.SIGCONT)]
        if type(child.ready['default_signals']) is not list or any(type(x) is not int for x in child.ready['default_signals']) or child.ready['default_signals'] != expected_signals or child.ready['blocked_declared_signals'] != [] or child.ready['ignored_signals'] != []:
            raise ValueError('worker actual signal policy mismatch')
        result['ready'].append(child.ready)
        owner.send({'kind':'register','ready':child.ready,'identity':child.identity}, deadline(SETUP_SECONDS))
        ack = owner.receive(deadline(SETUP_SECONDS))
        if ack == {'kind':'die_before_ack','role':role} and fault=='death_before_ack':os._exit(24)
        if ack.get('kind')=='pin_refused' and ack.get('role')==role and fault=='registration_refusal':
            raise RuntimeError('supervisor registration refused before RUN')
        if ack != {'kind':'pinned','role':role}:
            raise RuntimeError('supervisor registration refused before RUN')
        child.run_released = True
        return child
    def handoff(child):
        actual = process_stat(child.process.pid)
        # Fixed negative fault corrupts the declared expectation, not an outside PID.
        expected_session = -1 if fault == 'lost_membership' else os.getsid(0)
        if child.pidfd is None or child.collected is not None or actual['sid'] != expected_session or actual['pgid'] != child.ready['pgid']:
            raise RuntimeError('refusing lost/foreign group ownership')
        if os.waitid(os.P_PID, child.process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None:
            raise RuntimeError('refusing terminal group leader for handoff')
        with handoff_mask():
            os.tcsetpgrp(slave, actual['pgid'])
        if os.tcgetpgrp(slave) != actual['pgid']:
            raise RuntimeError('foreground handoff read-back mismatch')
        emit({'kind':'foreground','role':child.role,'pgid':actual['pgid']})
    def write_input(data):
        select.select([], [master], [], ACTION_SECONDS)
        pty_budget.permit(len(data))
        written=os.write(master,data);pty_budget.charge(written)
        if written != len(data):raise RuntimeError('short fixed PTY input write')
        emit({'kind':'input','bytes_hex':data.hex()})
    def read_output(expected):
        end=deadline(ACTION_SECONDS);data=bytearray()
        while len(data)<len(expected):
            select.select([master], [], [], remaining(end))
            try:chunk=budgeted_read(master,len(expected)-len(data),pty_budget)
            except BlockingIOError:continue
            if not chunk:raise EOFError('PTY closed before fixed output')
            data.extend(chunk)
        if bytes(data)!=expected:raise ValueError('fixed PTY output mismatch')
        emit({'kind':'output','bytes_hex':bytes(data).hex()})
    def stopped(child, sig):
        event=wait_event(child.process.pid,os.WSTOPPED,deadline(ACTION_SECONDS))
        if event['code']!=os.CLD_STOPPED or event['status']!=sig:
            raise ValueError('wrong actual job-control stop')
        emit({'kind':'stop','role':child.role,'code':event['code'],'signal':event['status']})
    try:
        me=process_stat(os.getpid())
        if me['pid']!=me['pgid'] or me['pid']!=me['sid'] or me['tty_nr']!=0:
            raise RuntimeError('coordinator new-session precondition failed')
        master,slave=acquire_register(os.openpty,lambda pair:[d.add(fd)for fd in pair])
        if fault=='after_pty':raise OSError(errno.EIO,'fixed failure after PTY acquisition')
        import fcntl
        fcntl.ioctl(slave,termios.TIOCSCTTY,0)
        os.set_blocking(master,False)
        saved,result['attributes']=configure(slave,isig=case!='interrupt_byte_control',tostop=case=='background_write_stop_resume')
        result['coordinator']=process_stat(os.getpid())
        owner.send({'kind':'coordinator_ready','identity':result['coordinator'],'tty':tty_identity(slave),'attributes':result['attributes'],'signal_policy':result['signal_policy']},deadline(SETUP_SECONDS))
        if case=='handoff_rejection':
            a=spawn('A1');b=spawn('X1',foreign=True)
            handoff(a)
            try:handoff(b)
            except RuntimeError:emit({'kind':'local_refusal','role':'X1'})
            else:raise AssertionError('foreign-session guard accepted')
            with handoff_mask():
                try:os.tcsetpgrp(slave,b.ready['pgid'])
                except OSError as error:
                    if error.errno!=errno.EPERM:raise
                    emit({'kind':'kernel_refusal','errno':error.errno})
                else:raise AssertionError('kernel foreign-session handoff accepted')
            r,w=d.pipe()
            try:os.tcgetpgrp(r)
            except OSError as error:
                if error.errno!=errno.ENOTTY:raise
                emit({'kind':'non_tty_refusal','errno':error.errno})
            else:raise AssertionError('non-tty foreground query accepted')
        else:
            a=spawn('A1');a2=spawn('A2',group=a.ready['pgid']) if case in ('identity_and_handoff','interrupt_foreground_A','interrupt_foreground_B') else None
            b=spawn('B1')
            if fault=='coordinator_death':
                # All released identities are already pinned by supervisor.
                os._exit(23)
            if fault=='coordinator_error':raise OSError(errno.EIO,'fixed coordinator ordinary error')
            if fault=='ignore_term':
                b.action('ignore_term');changed=b.done('ignore_term','')
                emit({'kind':'term_ignored','role':'B1','signal_policy':changed['signal_policy']})
                raise OSError(errno.EIO,'fixed failure after TERM policy action')
            if case=='identity_and_handoff':handoff(a);handoff(b)
            elif case.startswith('interrupt_foreground_'):
                target=b if case.endswith('_B') else a;handoff(target);write_input(b'\x03')
                victims=[b] if target is b else [a,a2]
                for child in victims:
                    event=wait_event(child.process.pid,os.WEXITED,deadline(ACTION_SECONDS))
                    if event['code']!=os.CLD_KILLED or event['status']!=signal.SIGINT:raise ValueError('wrong SIGINT terminal event')
                    emit({'kind':'terminated','role':child.role,'code':event['code'],'signal':event['status']})
                for child in children:
                    if child not in victims:
                        child.action('alive');child.done('alive','');emit({'kind':'alive','role':child.role})
            elif case=='interrupt_byte_control':
                handoff(b);b.action('read');write_input(b'\x03');b.done('read','03');emit({'kind':'read','role':'B1','bytes_hex':'03'})
            elif case in ('background_read_stop_resume','foreground_read_control'):
                handoff(b if case=='foreground_read_control' else a);b.action('read')
                if case=='background_read_stop_resume':
                    stopped(b,signal.SIGTTIN)
                    if fault=='stopped_coordinator_death':os._exit(25)
                    handoff(b);send_owned(b.pidfd,signal.SIGCONT);emit({'kind':'continue','role':'B1'})
                if fault!='action_timeout':write_input(b'X')
                b.done('read','58');emit({'kind':'read','role':'B1','bytes_hex':'58'})
            else:
                handoff(a);b.action('write')
                if case=='background_write_stop_resume':stopped(b,signal.SIGTTOU);handoff(b);send_owned(b.pidfd,signal.SIGCONT);emit({'kind':'continue','role':'B1'})
                read_output(b'W');b.done('write','57');emit({'kind':'write','role':'B1','bytes_hex':'57'})
        for child in children:
            observed=os.waitid(os.P_PID,child.process.pid,os.WEXITED|os.WNOHANG|os.WNOWAIT)
            if observed is None:child.action('exit')
    except BaseException as error:
        result['failure']=error_record(error)
    finally:
        for child in children:
            try:child.cleanup()
            except BaseException as error:result['cleanup_errors'].append(error_record(error))
            if child.collected is not None:result['workers'].append({'role':child.role,**child.collected})
        if saved is not None:
            try:
                with handoff_mask():os.tcsetpgrp(slave,os.getpgrp())
                termios.tcsetattr(slave,termios.TCSANOW,saved)
            except BaseException as error:result['cleanup_errors'].append(error_record(error))
        try:close_except(d,(command_fd,event_fd))
        except BaseException as error:result['cleanup_errors'].append(error_record(error))
        result['descriptor_cleanup']=d.record()
        result['descriptor_cleanup']['final_control_descriptors_pending']=2
        result['observed_bytes']=d.budget.observed
        if result['observed_bytes']>OBSERVED_LIMIT:result['cleanup_errors'].append(error_record(ValueError('total observed byte limit exceeded')))
        # Final record is chunked: no control frame may exceed FRAME_LIMIT.
        compact=dict(result)
        compact['ready_roles']=[item['role'] for item in result['ready']]
        compact['event_count']=len(result['events'])
        del compact['ready'];del compact['events']
        try:
            packed=pack_record(compact)
            width=256 if fault=='partial_result' else RESULT_CHUNK_SIZE
            for index,start in enumerate(range(0,len(packed),width)):
                owner.send({'kind':'result_chunk','index':index,'text':packed[start:start+width]},deadline(SETUP_SECONDS))
                if fault=='partial_result':return 0
            owner.send({'kind':'result_end','chunks':(len(packed)+width-1)//width,'encoding':record_encoding(compact)},deadline(SETUP_SECONDS))
        finally:
            d.finish()
    return 0


def drain_adopted(descriptors, pins, end):
    """Actual P_ALL collection and final ECHILD; metadata is hints only."""
    adopted=[]
    while True:
        try:
            event=os.waitid(os.P_ALL,0,os.WEXITED|os.WSTOPPED|os.WNOHANG|os.WNOWAIT)
        except ChildProcessError:
            return {'events':adopted,'final_echild':True}
        if event is not None:
            pid=event.si_pid
            # P_ALL actual direct-child event establishes wait eligibility.
            if event.si_code==os.CLD_STOPPED:
                consumed=os.waitid(os.P_PID,pid,os.WSTOPPED|os.WNOHANG)
                if consumed is None:raise RuntimeError('adopted stop disappeared')
                if pid not in pins:
                    pins[pid],_=pin_child(pid,descriptors,os.getpid())
                send_owned(pins[pid],signal.SIGCONT)
                send_owned(pins[pid],signal.SIGKILL)
                continue
            observed={'pid':pid,'code':event.si_code,'status':event.si_status}
            _,status=os.waitpid(pid,0)
            adopted.append({**observed,'returncode':os.waitstatus_to_exitcode(status)})
            continue
        # All post-RUN identities were pinned. Optional own-child hints allow
        # early pinning of running pre-RUN adoptees, but do not prove inventory.
        for pid in direct_children():
            if pid not in pins:
                try:pins[pid],_=pin_child(pid,descriptors,os.getpid())
                except OSError:
                    # Unknown pre-RUN child still follows fixed EOF/deadline exit.
                    continue
            send_owned(pins[pid],signal.SIGCONT)
            send_owned(pins[pid],signal.SIGKILL)
        select.select([],[],[],min(0.01,remaining(end)))


def supervisor(case,fault,command_fd,event_fd):
    d=Descriptors(SUPERVISOR_LIMIT);d.add(command_fd);d.add(event_fd)
    owner=Channel(command_fd,event_fd,budget=d.budget)
    if not boot(owner,'supervisor'):
        d.finish();return 0
    result={'case':case,'fault':fault,'supervisor_pid':os.getpid(),
            'coordinator_result':None,'coordinator_chunks':[],'coordinator_encoding':None,'coordinator_buffer_hex':'','coordinator_ready':None,'coordinator_returncode':None,
            'registrations':[],'registration_attempts':[],'refused_registration':None,'released_roles':[],'partial_events':[],'failure':None,
            'cleanup_errors':[],'adoption':None,'descriptor_cleanup':None,
            'coordinator_eof':False,'observed_control_bytes':0}
    child=None;pins={};chunks=result['coordinator_chunks'];ended=False
    def cancelled(signum,frame):
        raise RuntimeError('owned supervisor cancellation signal '+str(signum))
    for sig in (signal.SIGINT,signal.SIGTTIN,signal.SIGTTOU,signal.SIGTSTP,signal.SIGTERM,signal.SIGHUP,signal.SIGCONT):
        signal.signal(sig,cancelled if sig in (signal.SIGTERM,signal.SIGHUP,signal.SIGINT) else signal.SIG_DFL)
    signal.pthread_sigmask(signal.SIG_UNBLOCK,{signal.SIGINT,signal.SIGTTIN,signal.SIGTTOU,signal.SIGTSTP,signal.SIGTERM,signal.SIGHUP,signal.SIGCONT})
    result['signal_policy']=signal_policy()
    try:
        enable_subreaper()
        # Check real capabilities before permitting descendants/tty actions.
        self_fd=d.acquire(lambda:os.pidfd_open(os.getpid(),0));d.close(self_fd)
        direct_children()
        child=Child('coordinator',d)
        child.launch(BASE/'session_fixture.py',['coordinator',case,fault],subprocess.DEVNULL,subprocess.DEVNULL,session=True)
        child.pin(inject=fault=='pin_supervisor')
        child.start()
        end=deadline(SUPERVISOR_SECONDS)
        while True:
            if b'\n' in child.channel.buffer:
                readable=[child.event_read]+select.select([command_fd],[],[],0)[0]
            else:
                readable,_,_=select.select([child.event_read,command_fd],[],[],remaining(end))
            if command_fd in readable:
                request=owner.receive(end)
                if request!={'kind':'abort'}:raise ValueError('unexpected supervisor owner command')
                raise RuntimeError('owned caller requested abort')
            if child.event_read not in readable:continue
            try:message=child.channel.receive(end)
            except EOFError:
                result['coordinator_eof']=True
                break
            kind=message.get('kind')
            if kind=='coordinator_ready':
                if set(message)!={'kind','identity','tty','attributes','signal_policy'}:raise ValueError('coordinator readiness schema mismatch')
                if result['coordinator_ready']is not None:raise ValueError('duplicate coordinator readiness')
                result['coordinator_ready']=message
                actual=process_stat(child.process.pid)
                if message['identity']['pid']!=child.process.pid or actual['sid']!=child.process.pid or actual['pgid']!=child.process.pid or actual['ppid']!=os.getpid():raise ValueError('coordinator real identity mismatch')
            elif kind=='register':
                if set(message)!={'kind','ready','identity'}:raise ValueError('registration schema mismatch')
                ready=message['ready'];pid=ready['pid']
                if any(item['ready']['role']==ready['role'] or item['ready']['pid']==pid for item in result['registrations']):raise ValueError('duplicate worker registration')
                actual=process_stat(pid)
                if actual['ppid']!=child.process.pid or actual['starttime']!=message['identity']['starttime']:raise RuntimeError('grandchild registration identity mismatch')
                result['registration_attempts'].append(ready['role'])
                if fault=='registration_refusal':
                    result['refused_registration']={'ready':ready,'identity':message['identity']}
                    refused=OSError(errno.EIO,'fixed supervisor worker registration refusal')
                    result['failure']=error_record(refused)
                    child.channel.send({'kind':'pin_refused','role':ready['role'],'error':result['failure']},end)
                    continue
                fd,identity=pin_child(pid,d,child.process.pid)
                pins[pid]=fd
                # This grants a signal identity, not wait ownership before adoption.
                result['registrations'].append({'ready':ready,'identity':identity})
                if fault=='death_before_ack':
                    child.channel.send({'kind':'die_before_ack','role':ready['role']},end)
                else:
                    child.channel.send({'kind':'pinned','role':ready['role']},end)
                    result['released_roles'].append(ready['role'])
            elif kind=='observation':
                if set(message)!={'kind','event'}:raise ValueError('observation schema mismatch')
                result['partial_events'].append(message['event'])
            elif kind=='result_chunk':
                if set(message)!={'kind','index','text'} or type(message['index'])is not int or message['index']!=len(chunks) or type(message['text'])is not str or not 1<=len(message['text'])<=RESULT_CHUNK_SIZE:raise ValueError('result chunk order/type mismatch')
                if ended or sum(len(x)for x in chunks)+len(message['text'])>ENCODED_LIMIT:raise ValueError('result length/order limit')
                chunks.append(message['text'])
            elif kind=='result_end':
                if set(message)!={'kind','chunks','encoding'} or type(message['chunks'])is not int or message['chunks']!=len(chunks) or ended:raise ValueError('result end mismatch')
                result['coordinator_encoding']=message['encoding']
                result['coordinator_result']=unpack_record(''.join(chunks),message['encoding']);ended=True
            else:raise ValueError('unknown coordinator event')
        child.collect(deadline(ACTION_SECONDS))
        result['coordinator_returncode']=child.collected['returncode']
        if not ended or result['coordinator_returncode']!=0:raise RuntimeError('coordinator failed before complete evidence')
    except BaseException as error:
        if result['failure']is None:result['failure']=error_record(error)
        else:result['failure']['notes'].append('additional supervisor failure: '+repr(error))
    finally:
        # Registered grandchildren remain safe signal destinations through pidfds.
        for fd in pins.values():
            try:send_owned(fd,signal.SIGCONT);send_owned(fd,signal.SIGKILL)
            except BaseException as error:result['cleanup_errors'].append(error_record(error))
        if child is not None:
            try:child.cleanup()
            except BaseException as error:result['cleanup_errors'].append(error_record(error))
            if child.collected is not None:result['coordinator_returncode']=child.collected['returncode']
        # Coordinator collection precedes adopted-child wait ownership.
        try:result['adoption']=drain_adopted(d,pins,deadline(ACTION_SECONDS+SETUP_SECONDS))
        except BaseException as error:result['cleanup_errors'].append(error_record(error))
        try:close_except(d,(command_fd,event_fd))
        except BaseException as error:result['cleanup_errors'].append(error_record(error))
        result['descriptor_cleanup']=d.record();result['descriptor_cleanup']['final_control_descriptors_pending']=2
        result['observed_control_bytes']=d.budget.observed
        result['coordinator_buffer_hex']=unread_buffer(child)
        try:
            packed=pack_record(result)
            for index,start in enumerate(range(0,len(packed),RESULT_CHUNK_SIZE)):
                owner.send({'kind':'result_chunk','index':index,'text':packed[start:start+RESULT_CHUNK_SIZE]},deadline(SETUP_SECONDS))
            owner.send({'kind':'result_end','chunks':(len(packed)+RESULT_CHUNK_SIZE-1)//RESULT_CHUNK_SIZE,'encoding':record_encoding(result)},deadline(SETUP_SECONDS))
        finally:d.finish()
    return 0


def run_case(case,fault=''):
    """Caller owns only a new fixed supervisor, gated before any descendants."""
    if case not in FIXTURE_IDS or fault not in ('',)+FAULTS:raise ValueError('unsupported fixed fixture request')
    if threading.current_thread() is not threading.main_thread():raise ValueError('main-thread fixture owner required')
    if signal.getsignal(signal.SIGINT)!=signal.SIG_IGN and not callable(signal.getsignal(signal.SIGINT)):raise ValueError('catchable/ignored caller SIGINT required')
    if sys.platform!='linux' or signal.getsignal(signal.SIGCHLD)!=signal.SIG_DFL:raise ValueError('Linux/default SIGCHLD/exclusive wait ownership required')
    d=Descriptors(CALLER_LIMIT);child=None;record=None;chunks=[];encoding=None;ended=False;failure=None
    try:
        child=Child('supervisor',d)
        child.launch(BASE/'session_fixture.py',['supervisor',case,fault],subprocess.DEVNULL,subprocess.DEVNULL)
        child.pin(inject=fault=='pin_caller');child.start()
        end=deadline(SUPERVISOR_SECONDS+ACTION_SECONDS)
        while True:
            try:message=child.channel.receive(end)
            except EOFError:break
            if message.get('kind')=='result_chunk':
                if set(message)!={'kind','index','text'}or type(message['index'])is not int or message['index']!=len(chunks)or type(message['text'])is not str or not 1<=len(message['text'])<=RESULT_CHUNK_SIZE or ended:raise ValueError('supervisor result chunk mismatch')
                if sum(len(x)for x in chunks)+len(message['text'])>ENCODED_LIMIT:raise ValueError('supervisor result limit exceeded')
                chunks.append(message['text'])
            elif message.get('kind')=='result_end':
                if set(message)!={'kind','chunks','encoding'}or type(message['chunks'])is not int or message['chunks']!=len(chunks)or ended:raise ValueError('supervisor result end mismatch')
                encoding=message['encoding']
                record=unpack_record(''.join(chunks),encoding);ended=True
            else:raise ValueError('unknown supervisor result frame')
        child.collect(deadline(ACTION_SECONDS))
        if not ended or child.collected['returncode']!=0:raise RuntimeError('missing supervisor evidence or nonzero exit')
    except BaseException as error:
        failure=error_record(error)
    finally:
        try:
            if child is not None and child.process is not None and child.collected is None and child.pidfd is not None:
                # Each step runs even when a budget or released-close error occurs.
                for operation in (lambda:child.channel.send({'kind':'abort'},deadline(SETUP_SECONDS)),lambda:d.close(child.command_write)):
                    try:operation()
                    except BaseException as error:
                        if failure is None:failure=error_record(error)
                        else:failure['notes'].append('caller cooperative cleanup failure: '+repr(error))
                try:child.collect(deadline(SUPERVISOR_SECONDS+ACTION_SECONDS))
                except TimeoutError:
                    # Final wait is not a hard elapsed guarantee. The supervisor
                    # must finish its owned cleanup rather than be killed first.
                    pid,status=os.waitpid(child.process.pid,0)
                    child.process.returncode=os.waitstatus_to_exitcode(status)
                    child.collected={'pid':pid,'returncode':child.process.returncode,'event':None,'echild_after_collection':False}
                    try:os.waitpid(pid,os.WNOHANG)
                    except ChildProcessError:child.collected['echild_after_collection']=True
                    else:raise RuntimeError('supervisor remained waitable after final collection')
                    raise
            elif child is not None:child.cleanup()
        except BaseException as error:
            if failure is None:failure=error_record(error)
            else:failure['notes'].append('caller cleanup failure: '+repr(error))
        try:d.finish()
        except BaseException as error:
            if failure is None:failure=error_record(error)
            else:failure['notes'].append('caller descriptor failure: '+repr(error))
    return {'case':case,'fault':fault,'supervisor':record,'caller_failure':failure,
            'supervisor_result_complete':ended,'supervisor_returncode':child.collected['returncode']if child is not None and child.collected else None,
            'supervisor_echild_after_collection':child.collected['echild_after_collection']if child is not None and child.collected else False,
            'descriptor_cleanup':d.record(),'observed_control_bytes':d.budget.observed,'supervisor_chunks':chunks,'supervisor_encoding':encoding,'supervisor_buffer_hex':unread_buffer(child)}


if __name__=='__main__':
    status=2
    if len(sys.argv)==6 and sys.argv[1]in('supervisor','coordinator')and sys.argv[2]in FIXTURE_IDS and sys.argv[3]in('',)+FAULTS:
        function=supervisor if sys.argv[1]=='supervisor'else coordinator
        status=function(sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5]))
    os._exit(status)
