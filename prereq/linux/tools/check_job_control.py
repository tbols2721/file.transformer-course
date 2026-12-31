#!/usr/bin/env python3
"""Strict source-bound fixed native verification; import launches nothing."""
import argparse
import datetime
import io
import json
import os
from pathlib import Path
import platform
import sys
import unittest

BASE=Path(__file__).resolve().parents[2]
LAB=BASE/'linux/labs/04_job_control'
sys.path.insert(0,str(LAB))
import contract
import test_job_control
import test_receipt

TEST_NAMES=(
 'test_job_control.NativeTests.test_01_identity_and_handoff',
 'test_job_control.NativeTests.test_02_interrupt_foreground_A',
 'test_job_control.NativeTests.test_03_interrupt_foreground_B',
 'test_job_control.NativeTests.test_04_interrupt_byte_control',
 'test_job_control.NativeTests.test_05_background_read_stop_resume',
 'test_job_control.NativeTests.test_06_foreground_read_control',
 'test_job_control.NativeTests.test_07_background_write_allowed',
 'test_job_control.NativeTests.test_08_background_write_stop_resume',
 'test_job_control.NativeTests.test_09_handoff_rejection',
 'test_job_control.NativeTests.test_10_after_pty_failure_releases_endpoints',
 'test_job_control.NativeTests.test_11_after_spawn_failure_collects_preboot_worker',
 'test_job_control.NativeTests.test_12_caller_pin_failure_aborts_preboot_supervisor',
 'test_job_control.NativeTests.test_13_supervisor_pin_failure_aborts_preboot_coordinator',
 'test_job_control.NativeTests.test_14_coordinator_pin_failure_aborts_preboot_worker',
 'test_job_control.NativeTests.test_15_malformed_ready_refuses_actions',
 'test_job_control.NativeTests.test_16_missing_ready_times_out_then_collects',
 'test_job_control.NativeTests.test_17_ordinary_error_collects_registered_workers',
 'test_job_control.NativeTests.test_18_coordinator_death_adopts_and_collects',
 'test_job_control.NativeTests.test_19_ignore_term_requires_actual_kill_collection',
 'test_job_control.NativeTests.test_20_action_timeout_retains_started_read',
 'test_job_control.NativeTests.test_21_lost_membership_refuses_all_subsequent_actions',
 'test_job_control.NativeTests.test_22_after_release_close_error_attempts_every_reference_once',
 'test_job_control.NativeTests.test_23_real_interrupt_at_spawn_registration_collects_child',
 'test_job_control.NativeTests.test_28_second_pipe_allocation_failure_releases_first_pair',
 'test_job_control.NativeTests.test_29_death_before_registration_ack_collects_unreleased_worker',
 'test_job_control.NativeTests.test_30_supervisor_registration_refusal_prevents_run',
 'test_job_control.NativeTests.test_31_stopped_worker_coordinator_death_adopts_and_collects',
 'test_job_control.NativeTests.test_32_boolean_wire_phase_refused_without_native_dispatch',
 'test_job_control.NativeTests.test_33_real_interrupt_after_pipe_return_releases_both_references',
 'test_job_control.NativeTests.test_34_preboot_close_error_still_collects_owned_supervisor',
 'test_job_control.NativeTests.test_35_exhausted_abort_budget_still_closes_and_collects',
 'test_job_control.NativeTests.test_36_partial_coordinator_serialization_retains_observed_chunks',
 'test_receipt.ReceiptTests.test_24_plain_counts_and_dynamic_ids_required',
 'test_receipt.ReceiptTests.test_25_rehashed_policy_and_history_rejected',
 'test_receipt.ReceiptTests.test_26_identity_foreground_and_collected_result_rejected',
 'test_receipt.ReceiptTests.test_27_missing_eof_adoption_or_descriptor_release_rejected')


def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()

def runtime():return {'host':platform.node(),'surface':'Linux CLI owned fixture execution','kernel':platform.release(),'machine':platform.machine(),'python':platform.python_version(),'sys_platform':sys.platform}


def no_duplicates(items):
    out={}
    for key,value in items:
        if key in out:raise ValueError('duplicate JSON key')
        out[key]=value
    return out


def read_receipt(path):
    with Path(path).open()as f:
        return json.load(f,object_pairs_hook=no_duplicates,parse_constant=lambda value:(_ for _ in()).throw(ValueError('nonfinite JSON')))


def run_suite(checkpoint=None):
    sources=contract.source_hashes(BASE)
    record={'schema':'linux016-native-v1','scope':'fixed owned Linux016 mechanisms; no shell job implementation','status':'running','started_at':now(),'finished_at':None,'runtime':runtime(),'sources':sources,'tests':{'names':[],'count':0,'failures':[],'errors':[],'skipped':[]},'observations':{},'fault_observations':{},'transcript':'','failure':None,'ok':False}
    # Failure records intentionally have extra raw fields; accepted complete
    # records retain them too, with an exact schema checked by contract.
    if checkpoint:checkpoint(record)
    stream=io.StringIO()
    class Observed(unittest.TextTestResult):
        def startTest(self,test):
            super().startTest(test);record['tests']['names'].append(test.id())
        def stopTest(self,test):
            super().stopTest(test)
            record['tests']['count']=self.testsRun
            record['tests']['failures']=[{'name':t.id(),'traceback':s}for t,s in self.failures]
            record['tests']['errors']=[{'name':t.id(),'traceback':s}for t,s in self.errors]
            record['tests']['skipped']=[{'name':t.id(),'reason':s}for t,s in self.skipped]
            record['observations']=dict(test_job_control.OBSERVATIONS)
            record['fault_observations']=dict(test_job_control.FAULT_OBSERVATIONS)
            record['transcript']=stream.getvalue()
            if checkpoint:checkpoint(record)
    suite=unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromTestCase(test_job_control.NativeTests),unittest.defaultTestLoader.loadTestsFromTestCase(test_receipt.ReceiptTests)])
    try:
        result=unittest.TextTestRunner(stream=stream,verbosity=2,resultclass=Observed).run(suite)
        if record['tests']['names']!=list(TEST_NAMES):raise ValueError('actual test inventory drift')
        if sources!=contract.source_hashes(BASE):raise ValueError('source drift during native run')
        record['ok']=result.wasSuccessful()and result.testsRun==len(TEST_NAMES)and not result.skipped
        record['status']='complete'if record['ok']else'failed'
    except BaseException as error:
        record['status']='interrupted'if isinstance(error,KeyboardInterrupt)else'failed'
        record['failure']={'type':type(error).__name__,'message':str(error)}
    finally:
        record['finished_at']=now();record['transcript']=stream.getvalue()
        record['observations']=dict(test_job_control.OBSERVATIONS)
        record['fault_observations']=dict(test_job_control.FAULT_OBSERVATIONS)
        if checkpoint:checkpoint(record)
    return record


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--output',type=Path);group.add_argument('--check',type=Path)
    args=parser.parse_args(argv)
    if args.check:
        saved=read_receipt(args.check)
        # Every validation happens before native run_suite is entered.
        contract.validate_receipt(saved,BASE,TEST_NAMES)
        if not contract.exact(saved['runtime'],runtime()):raise ValueError('recorded runtime differs from current replay runtime')
        fresh=run_suite()
        contract.validate_receipt(fresh,BASE,TEST_NAMES)
        print('PASS exact 36 tests, fixed relations/bytes, source and runtime replay')
        return 0
    # Exclusive reservation and first persisted checkpoint precede any child.
    with args.output.open('x',encoding='utf-8')as output:
        def checkpoint(record):
            output.seek(0);output.write(json.dumps(record,indent=2,allow_nan=False)+'\n');output.truncate();output.flush();os.fsync(output.fileno())
        record=run_suite(checkpoint)
        if record['ok']:
            try:contract.validate_receipt(record,BASE,TEST_NAMES)
            except BaseException as error:
                record['ok']=False;record['status']='failed';record['failure']={'type':type(error).__name__,'message':str(error)};checkpoint(record)
    print(json.dumps({'ok':record['ok'],'count':record['tests']['count'],'record':str(args.output.resolve())}))
    return 0 if record['ok'] else 1


if __name__=='__main__':
    try:raise SystemExit(main())
    except (OSError,ValueError)as error:
        print(type(error).__name__+': '+str(error),file=sys.stderr);raise SystemExit(1)
