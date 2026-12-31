"""Independent corruptions of actual fixed evidence; never launches a fixture."""
import copy
import json
import unittest
import contract
from native_support import pack_record, record_encoding, RESULT_CHUNK_SIZE
import test_job_control


def reencode(value):
    if value.get('supervisor')is not None:
        supervisor=value['supervisor'];coordinator=supervisor.get('coordinator_result')
        if coordinator is not None:
            inner=pack_record(coordinator)
            supervisor['coordinator_encoding']=record_encoding(coordinator)
            supervisor['coordinator_chunks']=[inner[i:i+RESULT_CHUNK_SIZE]for i in range(0,len(inner),RESULT_CHUNK_SIZE)]
        packed=pack_record(value['supervisor'])
        value['supervisor_encoding']=record_encoding(value['supervisor'])
        value['supervisor_chunks']=[packed[i:i+RESULT_CHUNK_SIZE]for i in range(0,len(packed),RESULT_CHUNK_SIZE)]


class ReceiptTests(unittest.TestCase):
    def value(self):
        if 'identity_and_handoff'not in test_job_control.OBSERVATIONS:
            raise AssertionError('Run fixed native suite first; no implicit fixture execution')
        return copy.deepcopy(test_job_control.OBSERVATIONS['identity_and_handoff'])

    def reject_faults(self,mutations):
        for mutation in mutations:
            with self.subTest(fault_mutation=mutation):
                value=copy.deepcopy(test_job_control.FAULT_OBSERVATIONS)
                contract.validate_faults(value)
                mutation(value)
                for r in value.values():
                    if isinstance(r,dict) and 'supervisor' in r:reencode(r)
                with self.assertRaises(ValueError):contract.validate_faults(value)

    def test_24_plain_counts_and_dynamic_ids_required(self):
        mutations=[lambda r:r['descriptor_cleanup'].__setitem__('remaining_count',False),
                   lambda r:r.__setitem__('supervisor_returncode',False),
                   lambda r:r['supervisor']['coordinator_result'].__setitem__('event_count',2.0),
                   lambda r:r['supervisor']['registrations'][0]['ready'].__setitem__('default_signals',[2,21,22,20,15,True,18])]
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                r=self.value();mutation(r);reencode(r)
                with self.assertRaises(ValueError):contract.validate_case(r,'identity_and_handoff')

        self.reject_faults([
            lambda r:r['close_after_release'].__setitem__('remaining',False),
            lambda r:r['second_pipe_allocation'].__setitem__('calls',2.0),
            lambda r:r['second_pipe_allocation']['result'].__setitem__('supervisor_buffer_hex','7b'),
            lambda r:r['pipe_interrupt']['result'].__setitem__('supervisor_buffer_hex',None)])

    def test_25_rehashed_policy_and_history_rejected(self):
        mutations=[lambda r:r['supervisor']['coordinator_result']['attributes'].__setitem__('lflag',0),
                   lambda r:r['supervisor']['partial_events'].reverse(),
                   lambda r:r['supervisor']['partial_events'][0].__setitem__('kind','unknown'),
                   lambda r:r['supervisor']['registrations'][0]['ready'].__setitem__('blocked_declared_signals',[2])]
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                r=self.value();mutation(r);reencode(r)
                with self.assertRaises(ValueError):contract.validate_case(r,'identity_and_handoff')

        self.reject_faults([
            lambda r:r['ignore_term']['supervisor']['partial_events'][0]['signal_policy'].__setitem__('ignored',[]),
            lambda r:r['lost_membership']['supervisor']['partial_events'].append({'kind':'foreground','role':'A1','pgid':1})])

    def test_26_identity_foreground_and_collected_result_rejected(self):
        mutations=[lambda r:r['supervisor']['registrations'][1]['ready'].__setitem__('pid',r['supervisor']['registrations'][0]['ready']['pid']),
                   lambda r:r['supervisor']['partial_events'][0].__setitem__('pgid',1),
                   lambda r:r['supervisor']['coordinator_result']['workers'][0].__setitem__('returncode',-9),
                   lambda r:r['supervisor']['coordinator_result']['workers'][0].__setitem__('echild_after_collection',False)]
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                r=self.value();mutation(r);reencode(r)
                with self.assertRaises(ValueError):contract.validate_case(r,'identity_and_handoff')

        self.reject_faults([
            lambda r:r['coordinator_death']['supervisor']['adoption']['events'][0].__setitem__('returncode',False),
            lambda r:r['pin_coordinator']['supervisor']['coordinator_result']['workers'][0].__setitem__('pid',1)])

    def test_27_missing_eof_adoption_or_descriptor_release_rejected(self):
        mutations=[lambda r:r['supervisor'].__setitem__('coordinator_eof',False),
                   lambda r:r['supervisor']['adoption'].__setitem__('final_echild',False),
                   lambda r:r['descriptor_cleanup'].__setitem__('remaining_count',1),
                   lambda r:r.__setitem__('supervisor_buffer_hex','7b'),
                   lambda r:r['supervisor'].__setitem__('coordinator_buffer_hex','7b'),
                   lambda r:r['supervisor'].__setitem__('cleanup_errors',[{'type':'OSError'}])]
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                r=self.value();mutation(r);reencode(r)
                with self.assertRaises(ValueError):contract.validate_case(r,'identity_and_handoff')

        self.reject_faults([
            lambda r:r['coordinator_death']['supervisor']['adoption'].__setitem__('final_echild',False),
            lambda r:r['pin_caller'].__setitem__('supervisor_result_complete',True)])
