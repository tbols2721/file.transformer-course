"""Hand-expected owned native mechanisms and cleanup faults; no import-time run."""
import errno
import base64
import hashlib
import zlib
import os
import signal
import unittest
from unittest import mock

import contract
import session_fixture as fixture
from native_support import Descriptors, Channel, ByteBudget, pack_record, unpack_record, record_encoding, budgeted_read, RESULT_CHUNK_SIZE, CALLER_LIMIT, SUPERVISOR_LIMIT, COORDINATOR_LIMIT, WORKER_LIMIT

OBSERVATIONS={}
FAULT_OBSERVATIONS={}


def complete_cleanup(test,result):
    test.assertEqual(result['descriptor_cleanup']['remaining_count'],0)
    test.assertEqual(result['descriptor_cleanup']['acquired_count'],result['descriptor_cleanup']['close_attempt_count'])
    test.assertEqual(type(result['supervisor_returncode']),int)
    test.assertEqual(result['supervisor_returncode'],0)
    test.assertIs(result['supervisor_echild_after_collection'],True)
    if result['supervisor']is not None:
        sup=result['supervisor']
        test.assertEqual(sup['cleanup_errors'],[])
        test.assertIs(sup['adoption']['final_echild'],True)
        c=sup['coordinator_result']
        if c is not None:
            test.assertEqual(c['cleanup_errors'],[])
            test.assertEqual(c['descriptor_cleanup']['remaining_count'],2)
            for child in c['workers']:
                test.assertIs(child['echild_after_collection'],True)
                test.assertIn(child['returncode'],(0,-1,-9,-15))


class NativeTests(unittest.TestCase):
    def observed(self,case):
        result=fixture.run_case(case)
        OBSERVATIONS[case]=result
        contract.validate_case(result,case)
        return result

    def fault(self,name,case='identity_and_handoff'):
        result=fixture.run_case(case,name)
        FAULT_OBSERVATIONS[name]=result
        complete_cleanup(self,result)
        return result

    def test_01_identity_and_handoff(self):self.observed('identity_and_handoff')
    def test_02_interrupt_foreground_A(self):self.observed('interrupt_foreground_A')
    def test_03_interrupt_foreground_B(self):self.observed('interrupt_foreground_B')
    def test_04_interrupt_byte_control(self):self.observed('interrupt_byte_control')
    def test_05_background_read_stop_resume(self):self.observed('background_read_stop_resume')
    def test_06_foreground_read_control(self):self.observed('foreground_read_control')
    def test_07_background_write_allowed(self):self.observed('background_write_allowed')
    def test_08_background_write_stop_resume(self):self.observed('background_write_stop_resume')
    def test_09_handoff_rejection(self):self.observed('handoff_rejection')

    def test_10_after_pty_failure_releases_endpoints(self):
        r=self.fault('after_pty');c=r['supervisor']['coordinator_result']
        self.assertEqual(c['failure']['errno'],errno.EIO)
        self.assertEqual(c['workers'],[]);self.assertEqual(c['ready_roles'],[])
        self.assertEqual(r['supervisor']['registrations'],[])

    def test_11_after_spawn_failure_collects_preboot_worker(self):
        r=self.fault('after_spawn');c=r['supervisor']['coordinator_result']
        self.assertEqual(c['failure']['errno'],errno.EIO)
        self.assertEqual(c['ready_roles'],[])
        self.assertEqual([(w['role'],w['returncode'])for w in c['workers']],[('A1',0)])
        self.assertEqual(r['supervisor']['registrations'],[])

    def test_12_caller_pin_failure_aborts_preboot_supervisor(self):
        r=self.fault('pin_caller')
        self.assertEqual(r['caller_failure']['errno'],errno.EIO)
        self.assertIsNone(r['supervisor']);self.assertIs(r['supervisor_result_complete'],False)

    def test_13_supervisor_pin_failure_aborts_preboot_coordinator(self):
        r=self.fault('pin_supervisor');s=r['supervisor']
        self.assertEqual(s['failure']['errno'],errno.EIO)
        self.assertIsNone(s['coordinator_result'])
        self.assertEqual(s['registrations'],[]);self.assertEqual(s['coordinator_returncode'],0)

    def test_14_coordinator_pin_failure_aborts_preboot_worker(self):
        r=self.fault('pin_coordinator');c=r['supervisor']['coordinator_result']
        self.assertEqual(c['failure']['errno'],errno.EIO)
        self.assertEqual(c['ready_roles'],[])
        self.assertEqual([(w['role'],w['returncode'])for w in c['workers']],[('A1',0)])
        self.assertEqual(r['supervisor']['registrations'],[])

    def test_15_malformed_ready_refuses_actions(self):
        r=self.fault('malformed_ready');c=r['supervisor']['coordinator_result']
        self.assertEqual(c['failure']['type'],'ValueError')
        self.assertEqual(r['supervisor']['partial_events'],[])
        self.assertNotIn('B1',c['ready_roles'])
        self.assertEqual(next(w['returncode']for w in c['workers']if w['role']=='B1'),0)

    def test_16_missing_ready_times_out_then_collects(self):
        r=self.fault('missing_ready');c=r['supervisor']['coordinator_result']
        self.assertEqual(c['failure']['type'],'TimeoutError')
        self.assertEqual(r['supervisor']['partial_events'],[])
        self.assertNotIn('B1',c['ready_roles'])
        self.assertEqual(next(w['returncode']for w in c['workers']if w['role']=='B1'),0)

    def test_17_ordinary_error_collects_registered_workers(self):
        r=self.fault('coordinator_error');c=r['supervisor']['coordinator_result']
        self.assertEqual(c['failure']['errno'],errno.EIO)
        self.assertEqual(c['ready_roles'],['A1','A2','B1'])
        self.assertEqual(r['supervisor']['partial_events'],[])
        self.assertEqual(len(c['workers']),3)

    def test_18_coordinator_death_adopts_and_collects(self):
        r=self.fault('coordinator_death');s=r['supervisor']
        self.assertEqual(s['coordinator_returncode'],23)
        self.assertEqual(s['failure']['type'],'RuntimeError')
        self.assertIsNone(s['coordinator_result'])
        registered={v['ready']['pid']for v in s['registrations']}
        self.assertEqual({v['pid']for v in s['adoption']['events']},registered)
        self.assertEqual(len(registered),3)
        for event in s['adoption']['events']:self.assertIn(event['returncode'],(0,-1,-9,-15))

    def test_19_ignore_term_requires_actual_kill_collection(self):
        r=self.fault('ignore_term');c=r['supervisor']['coordinator_result']
        self.assertEqual(c['failure']['errno'],errno.EIO)
        self.assertEqual(next(w['returncode']for w in c['workers']if w['role']=='B1'),-9)
        self.assertIn({'kind':'term_ignored','role':'B1','signal_policy':{'default':[2,21,22,20,1,18],'ignored':[15],'handled':[],'blocked':[]}},r['supervisor']['partial_events'])

    def test_20_action_timeout_retains_started_read(self):
        r=self.fault('action_timeout','foreground_read_control');c=r['supervisor']['coordinator_result']
        self.assertEqual(c['failure']['type'],'TimeoutError')
        self.assertEqual([x['kind']for x in r['supervisor']['partial_events']],['foreground'])
        self.assertFalse(any(x['kind']=='input'for x in r['supervisor']['partial_events']))
        self.assertEqual(len(c['workers']),2)

    def test_21_lost_membership_refuses_all_subsequent_actions(self):
        r=self.fault('lost_membership');c=r['supervisor']['coordinator_result']
        self.assertEqual(c['failure']['type'],'RuntimeError')
        self.assertEqual(r['supervisor']['partial_events'],[])
        self.assertEqual(len(c['workers']),3)

    def test_22_after_release_close_error_attempts_every_reference_once(self):
        d=Descriptors();r,w=d.pipe();real_close=os.close;calls=[]
        def faulty(fd):
            real_close(fd);calls.append(fd)
            if len(calls)==1:raise OSError(errno.EIO,'fixed close result after release')
        try:
            with mock.patch('native_support.os.close',side_effect=faulty):
                with self.assertRaises(OSError)as raised:d.finish()
            self.assertEqual(raised.exception.errno,errno.EIO)
            self.assertEqual(set(calls),{r,w});self.assertEqual(len(calls),2)
            self.assertEqual(d.owned,set())
            closed_errnos=[]
            for fd in (r,w):
                with self.assertRaises(OSError)as closed:os.fstat(fd)
                self.assertEqual(closed.exception.errno,errno.EBADF)
                closed_errnos.append(closed.exception.errno)
            FAULT_OBSERVATIONS['close_after_release']={'calls':calls,'errno':raised.exception.errno,'remaining':len(d.owned),'closed_errnos':closed_errnos}
        finally:
            for fd in tuple(d.owned):d.close(fd)

    def test_23_real_interrupt_at_spawn_registration_collects_child(self):
        real_popen=fixture.subprocess.Popen;children=[]
        def interrupt_after_spawn(*args,**kwargs):
            child=real_popen(*args,**kwargs);children.append(child)
            os.kill(os.getpid(),signal.SIGINT)
            return child
        with mock.patch.object(fixture.subprocess,'Popen',side_effect=interrupt_after_spawn):
            result=fixture.run_case('identity_and_handoff')
        FAULT_OBSERVATIONS['spawn_interrupt']=result
        self.assertEqual(len(children),1)
        self.assertEqual(result['caller_failure']['type'],'KeyboardInterrupt')
        self.assertIsNone(result['supervisor'])
        complete_cleanup(self,result)
        with self.assertRaises(ChildProcessError):os.waitpid(children[0].pid,os.WNOHANG)


    def test_28_second_pipe_allocation_failure_releases_first_pair(self):
        real_pipe=os.pipe;acquired=[];calls=0
        def second_failure():
            nonlocal calls
            calls+=1
            if calls==2:raise OSError(errno.EMFILE,'fixed second pipe allocation failure')
            pair=real_pipe();acquired.extend(pair);return pair
        with mock.patch('native_support.os.pipe',side_effect=second_failure):
            result=fixture.run_case('identity_and_handoff')
        closed_errnos=[]
        for fd in acquired:
            with self.assertRaises(OSError)as released:os.fstat(fd)
            self.assertEqual(released.exception.errno,errno.EBADF)
            closed_errnos.append(released.exception.errno)
        self.assertEqual(calls,2);self.assertEqual(len(acquired),2)
        self.assertEqual(result['caller_failure']['errno'],errno.EMFILE)
        self.assertIsNone(result['supervisor_returncode'])
        self.assertEqual(result['descriptor_cleanup'],{'acquired_count':2,'close_attempt_count':2,'remaining_count':0})
        FAULT_OBSERVATIONS['second_pipe_allocation']={'result':result,'calls':calls,'acquired':acquired,'closed_errnos':closed_errnos}


    def test_29_death_before_registration_ack_collects_unreleased_worker(self):
        r=self.fault('death_before_ack');sup=r['supervisor']
        self.assertEqual(sup['coordinator_returncode'],24)
        self.assertEqual(sup['registration_attempts'],['A1'])
        self.assertEqual(sup['released_roles'],[])
        self.assertEqual(sup['partial_events'],[])
        self.assertEqual({e['pid']for e in sup['adoption']['events']},{sup['registrations'][0]['ready']['pid']})

    def test_30_supervisor_registration_refusal_prevents_run(self):
        r=self.fault('registration_refusal');sup=r['supervisor']
        self.assertEqual(sup['failure']['errno'],errno.EIO)
        self.assertEqual(sup['registration_attempts'],['A1'])
        self.assertEqual(sup['registrations'],[]);self.assertEqual(sup['released_roles'],[])
        self.assertEqual(sup['partial_events'],[])
        self.assertEqual(sup['coordinator_returncode'],0)
        self.assertEqual(sup['coordinator_result']['failure']['message'],'supervisor registration refused before RUN')
        self.assertEqual(sup['coordinator_result']['workers'][0]['pid'],sup['refused_registration']['ready']['pid'])
        self.assertEqual(sup['coordinator_result']['workers'][0]['returncode'],0)
        self.assertEqual(sup['adoption']['events'],[])

    def test_31_stopped_worker_coordinator_death_adopts_and_collects(self):
        r=self.fault('stopped_coordinator_death','background_read_stop_resume');sup=r['supervisor']
        self.assertEqual(sup['coordinator_returncode'],25)
        self.assertEqual(sup['released_roles'],['A1','B1'])
        self.assertEqual(sup['partial_events'][1],{'kind':'stop','role':'B1','code':5,'signal':21})
        self.assertEqual({e['pid']for e in sup['adoption']['events']},{v['ready']['pid']for v in sup['registrations']})

    def test_32_boolean_wire_phase_refused_without_native_dispatch(self):
        child=object.__new__(fixture.Child);child.role='B1';child.phase=0;child.exit_requested=False
        child.channel=mock.Mock();child.channel.receive.return_value={'kind':'action','role':'B1','phase':True,'action':'read'}
        with self.assertRaises(ValueError):child.action('read')
        self.assertEqual(child.channel.send.call_count,1)
        child.phase=1;child.channel.receive.return_value={'kind':'done','role':'B1','phase':True,'action':'read','bytes_hex':'58'}
        with self.assertRaises(ValueError):child.done('read','58')
        self.assertEqual(child.channel.send.call_count,1)
        with mock.patch('native_support.os.read')as read:
            with self.assertRaises(ValueError):budgeted_read(123,1,ByteBudget(0))
            read.assert_not_called()
        literal={'kind':'fixed'};encoded=pack_record(literal);metadata=record_encoding(literal)
        self.assertEqual(unpack_record(encoded,metadata),literal)
        for change in ({'decoded_length':True},{'decoded_length':1},{'decoded_sha256':'0'*64},{'codec':'unknown'}):
            bad=dict(metadata);bad.update(change)
            with self.assertRaises(ValueError):unpack_record(encoded,bad)
        raw=base64.b64decode(encoded)
        for broken in (raw[:-2],raw+b'extra',raw+zlib.compress(b'{}')):
            with self.assertRaises(ValueError):unpack_record(base64.b64encode(broken).decode(),metadata)
        with self.assertRaises(ValueError):unpack_record(base64.b64encode(zlib.compress(b' '*16385)).decode())
        duplicate=b'{"a":1,"a":2}'
        with self.assertRaises(ValueError):unpack_record(base64.b64encode(zlib.compress(duplicate)).decode())
        with mock.patch('native_support.os.set_blocking'),mock.patch('native_support.select.select',return_value=([123],[],[])),mock.patch('native_support.os.read',return_value=b'ab')as read:
            channel=Channel(123,None,budget=ByteBudget(2))
            with self.assertRaises(ValueError):channel.receive(fixture.deadline(1))
            self.assertEqual(read.call_args_list,[mock.call(123,2)])
            self.assertEqual(channel.budget.observed,2);self.assertEqual(channel.observed,2)
            self.assertEqual(channel.buffer,b'ab')
            held=mock.Mock();held.channel=channel
            self.assertEqual(fixture.unread_buffer(held),'6162')
            self.assertEqual(bytes.fromhex(fixture.unread_buffer(held)),b'ab')
            self.assertEqual(fixture.unread_buffer(None),'')
        self.assertEqual(CALLER_LIMIT+SUPERVISOR_LIMIT+COORDINATOR_LIMIT+3*WORKER_LIMIT,24576)
        self.assertEqual((CALLER_LIMIT,SUPERVISOR_LIMIT,COORDINATOR_LIMIT,WORKER_LIMIT),(4096,7168,7168,2048))
        for limit in (CALLER_LIMIT,SUPERVISOR_LIMIT,COORDINATOR_LIMIT,WORKER_LIMIT):
            budget=ByteBudget(limit);budget.charge(limit)
            with mock.patch('native_support.os.read')as read:
                with self.assertRaises(ValueError):budgeted_read(123,1,budget)
                read.assert_not_called()
            with self.assertRaises(ValueError):budget.permit(1)
            self.assertEqual(budget.observed,limit)
        self.assertEqual(RESULT_CHUNK_SIZE,960)
        encoded_text='A'*RESULT_CHUNK_SIZE
        frame={'kind':'result_chunk','index':21,'text':encoded_text}
        import json
        self.assertLessEqual(len(json.dumps(frame,separators=(',',':')).encode())+1,1024)
        with mock.patch('native_support.os.set_blocking'),mock.patch('native_support.select.select',return_value=([123],[],[])),mock.patch('native_support.os.read',side_effect=[b'{"kind":',b''])as read:
            channel=Channel(123,None,budget=ByteBudget(800))
            with self.assertRaises(ValueError):channel.receive(fixture.deadline(1))
            held=mock.Mock();held.channel=channel
            self.assertEqual(fixture.unread_buffer(held),'7b226b696e64223a')
            self.assertEqual(channel.budget.observed,8)
        fake=mock.Mock();fake.channel.buffer=bytearray(b'{"kind":')
        fake.channel.receive.side_effect=ValueError('fixed incomplete transport')
        fake.process.pid=777;fake.pidfd=1;fake.command_write=999;fake.collected=None
        def collected(end):
            fake.collected={'returncode':0,'echild_after_collection':True}
        fake.collect.side_effect=collected
        with mock.patch.object(fixture,'Child',return_value=fake),mock.patch.object(fixture.subprocess,'Popen',side_effect=AssertionError('no native dispatch'))as popen:
            result=fixture.run_case('identity_and_handoff')
            popen.assert_not_called()
        self.assertEqual(result['supervisor_buffer_hex'],'7b226b696e64223a')
        self.assertEqual(result['caller_failure']['message'],'fixed incomplete transport')
        self.assertIs(result['supervisor_result_complete'],False)
        self.assertEqual(result['supervisor_chunks'],[])
        self.assertIs(result['supervisor_echild_after_collection'],True)
        import copy
        for name in ('second_pipe_allocation','pipe_interrupt'):
            baseline={'result':{'case':'identity_and_handoff','fault':'','supervisor':None,'caller_failure':{'type':'OSError'if name=='second_pipe_allocation'else'KeyboardInterrupt','errno':24 if name=='second_pipe_allocation'else None,'message':'[Errno 24] fixed second pipe allocation failure'if name=='second_pipe_allocation'else'','notes':[]},'supervisor_result_complete':False,'supervisor_returncode':None,'supervisor_echild_after_collection':False,'descriptor_cleanup':{'acquired_count':2,'close_attempt_count':2,'remaining_count':0},'observed_control_bytes':0,'supervisor_chunks':[],'supervisor_encoding':None,'supervisor_buffer_hex':''},'acquired':[17,18],'closed_errnos':[9,9]}
            if name=='second_pipe_allocation':baseline['calls']=2
            with mock.patch.object(contract,'FAULT_NAMES',(name,)):
                self.assertEqual(contract.validate_faults({name:baseline}),{name:baseline})
                for invalid in ('7b',None,False):
                    bad=copy.deepcopy(baseline);bad['result']['supervisor_buffer_hex']=invalid
                    with self.assertRaises(ValueError):contract.validate_faults({name:bad})

    def test_33_real_interrupt_after_pipe_return_releases_both_references(self):
        real_pipe=os.pipe;acquired=[]
        def interrupt_after_pipe():
            pair=real_pipe();acquired.extend(pair);os.kill(os.getpid(),signal.SIGINT);return pair
        with mock.patch('native_support.os.pipe',side_effect=interrupt_after_pipe):
            result=fixture.run_case('identity_and_handoff')
        errnos=[]
        for fd in acquired:
            with self.assertRaises(OSError)as released:os.fstat(fd)
            self.assertEqual(released.exception.errno,errno.EBADF);errnos.append(released.exception.errno)
        self.assertEqual(len(acquired),2)
        self.assertEqual(result['caller_failure']['type'],'KeyboardInterrupt')
        self.assertIsNone(result['supervisor_returncode'])
        self.assertEqual(result['descriptor_cleanup'],{'acquired_count':2,'close_attempt_count':2,'remaining_count':0})
        FAULT_OBSERVATIONS['pipe_interrupt']={'result':result,'acquired':acquired,'closed_errnos':errnos}


    def test_34_preboot_close_error_still_collects_owned_supervisor(self):
        real_init=fixture.Child.__init__;real_close=Descriptors.close;root=[];attempts=[]
        def tracked(child,*args,**kwargs):
            real_init(child,*args,**kwargs);root.append(child)
        def after_release(d,fd):
            real_close(d,fd)
            if root and fd==root[0].command_write:
                attempts.append(fd);raise OSError(errno.EIO,'fixed writer close result after release')
        with mock.patch.object(fixture.Child,'__init__',tracked),mock.patch.object(Descriptors,'close',after_release):
            result=fixture.run_case('identity_and_handoff','pin_caller')
        self.assertEqual(len(attempts),1);complete_cleanup(self,result)
        self.assertEqual(result['caller_failure']['errno'],5)
        self.assertIn('post-spawn pidfd',result['caller_failure']['message'])
        self.assertTrue(any('writer close result after release'in n for n in result['caller_failure']['notes']))
        self.assertIsNone(result['supervisor'])
        FAULT_OBSERVATIONS['close_during_preboot_cleanup']=result

    def test_35_exhausted_abort_budget_still_closes_and_collects(self):
        def exhausted(child,role=None):
            child.descriptors.budget.limit=child.descriptors.budget.observed
            raise ValueError('fixed budget fault before supervisor BOOT')
        with mock.patch.object(fixture.Child,'start',exhausted):
            result=fixture.run_case('identity_and_handoff')
        complete_cleanup(self,result)
        self.assertEqual(result['caller_failure']['type'],'ValueError')
        self.assertEqual(result['caller_failure']['message'],'fixed budget fault before supervisor BOOT')
        self.assertTrue(any('observer total byte limit exceeded'in n for n in result['caller_failure']['notes']))
        self.assertEqual(result['observed_control_bytes'],0)
        self.assertIsNone(result['supervisor'])
        FAULT_OBSERVATIONS['abort_budget_exhausted']=result


    def test_36_partial_coordinator_serialization_retains_observed_chunks(self):
        r=self.fault('partial_result');sup=r['supervisor']
        self.assertEqual(sup['coordinator_returncode'],0)
        self.assertIsNone(sup['coordinator_result']);self.assertIsNone(sup['coordinator_encoding'])
        self.assertEqual(len(sup['coordinator_chunks']),1)
        self.assertEqual(len(sup['coordinator_chunks'][0]),256)
        self.assertEqual(sup['failure']['type'],'RuntimeError')
        self.assertEqual(sup['released_roles'],['A1','A2','B1'])
        self.assertEqual(sup['adoption']['events'],[])
