import copy
import errno
import os
from pathlib import Path
import tempfile
import subprocess
import unittest
from unittest.mock import patch

import child_probe
import contract
import descriptor_lab as lab


class NativeFixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.observed=lab.run_all()

    def test_full_literal_contract(self):
        contract.validate_observations(self.observed)

    def test_dup_read_order_and_shared_offsets(self):
        r=self.observed["offsets"]
        self.assertEqual(r["reads_hex"],["4142","4344","4142"])
        self.assertEqual(r["offsets_after_three_reads"],[4,4,2])
        self.assertNotEqual(r["reads_hex"],["4142","4142","4142"])

    def test_close_only_one_reference_then_regular_eof(self):
        r=self.observed["offsets"]
        self.assertEqual(r["duplicate_after_original_close_hex"],"4546")
        self.assertEqual(r["duplicate_eof_hex"],"")
        self.assertEqual(r["reopened_next_hex"],"4344")

    def test_flags_per_entry_and_shared_description(self):
        self.assertEqual(self.observed["flags"],{"default_inheritable":[False,False,False],
            "after_set_original_inheritable":[True,False,False],"append_status_after_set_duplicate":[True,True,False]})

    def test_true_fork_not_exec_flag_semantics(self):
        self.assertEqual(self.observed["fork"],{"before_inheritable":False,"child_read_hex":"4142",
            "parent_inheritable":False,"parent_offset":2,"parent_next_hex":"4344","child_returncode":0,"reaped":True})

    def test_each_exec_policy_identity_bytes_and_shared_offset(self):
        for name,state,offset,parent in [("noninherit_close_false","closed",0,False),
            ("inherit_close_false","fixture",1,True),("inherit_close_true","closed",0,True),
            ("noninherit_pass_explicit","fixture",1,False)]:
            with self.subTest(name=name):
                r=self.observed["exec"][name]
                self.assertEqual(r["state"],state);self.assertEqual(r["parent_offset"],offset)
                self.assertEqual(r["bytes_hex"],"41" if state=="fixture" else None)
                self.assertIs(r["parent_inheritable"],parent)

    def test_pipe_drained_is_not_eof_while_writer_open(self):
        r=self.observed["pipe_drained"]
        self.assertEqual(r["first_read"],{"state":"data","bytes_hex":"58"})
        self.assertEqual(r["second_read"],{"state":"data","bytes_hex":"59"})
        self.assertEqual(r["before_close"],{"state":"would_block","bytes_hex":None})
        self.assertEqual(r["after_child_close"],{"state":"eof","bytes_hex":""})

    def test_retained_parent_writer_negative_control(self):
        r=self.observed["pipe_retained"]
        self.assertEqual(r["after_child_close"],{"state":"would_block","bytes_hex":None})
        self.assertEqual(r["after_spare_close"],{"state":"eof","bytes_hex":""})

    def test_buffered_data_survives_last_writer_close(self):
        r=self.observed["pipe_buffered"]
        self.assertEqual(r["after_child_close"],{"state":"data","bytes_hex":"59"})
        self.assertEqual(r["after_drain"],{"state":"eof","bytes_hex":""})

    def test_all_handshake_children_reaped_with_status(self):
        for name in ["pipe_drained","pipe_retained","pipe_buffered"]:
            self.assertEqual(self.observed[name]["child_returncode"],0)
            self.assertIs(self.observed[name]["reaped"],True)

    def test_bad_control_and_timeout_are_failures_not_eof_proofs(self):
        self.assertEqual(self.observed["bad_control"],{"failure":"rejected_control","stdout_hex":"",
            "stderr_hex":b"unexpected close command\n".hex(),"child_returncode":2,"reaped":True})
        self.assertEqual(self.observed["missing_ack"],{"failure":"missing_acknowledgement","child_returncode":-9,"reaped":True})
        self.assertEqual(self.observed["spawn_failure"],{"failure":"spawn_error","child_launched":False})

    def test_bash_exact_stdout_and_expected_failure(self):
        r=self.observed["bash"]
        self.assertEqual(bytes.fromhex(r["stdout_hex"]),b"err-B\ncombined=out-A,err-A\nstdout-only=out-B\nallocated=alpha,beta\nclosed=yes\n")
        self.assertEqual(r["returncode"],0)
        self.assertIn(b"invalid file descriptor: Bad file descriptor\n",bytes.fromhex(r["stderr_hex"]))

    def test_checker_rejects_independent_semantic_and_type_corruptions(self):
        mutations=[lambda x:x["offsets"].update(reads_hex=["4142","4142","4142"]),
            lambda x:x["fork"].update(parent_offset=0),lambda x:x["flags"].update(after_set_original_inheritable=[True,True,False]),
            lambda x:x["exec"]["noninherit_pass_explicit"].update(parent_inheritable=True),
            lambda x:x["exec"]["inherit_close_false"].update(state="wrong_object"),
            lambda x:x["pipe_retained"].update(after_child_close={"state":"eof","bytes_hex":""}),
            lambda x:x["pipe_buffered"].update(after_child_close={"state":"eof","bytes_hex":""}),
            lambda x:x["pipe_drained"].update(child_returncode=False),lambda x:x["fork"].update(parent_offset=2.0),
            lambda x:x["missing_ack"].update(reaped=False),lambda x:x.update(extra={}),
            lambda x:x["bash"].update(returncode=False),lambda x:x["bash"].update(stderr_hex=""),
            lambda x:x["bash"].update(stdout_hex=""),lambda x:x["flags"].update(default_inheritable=[0,0,0])]
        for mutation in mutations:
            r=copy.deepcopy(self.observed);mutation(r)
            with self.assertRaises(ValueError):contract.validate_observations(r)


class AcquisitionFailures(unittest.TestCase):
    def test_owned_descriptor_context_closes_on_exception(self):
        r,w=os.pipe()
        with self.assertRaisesRegex(RuntimeError,"owned failure"):
            with lab.descriptors() as (owned,close):
                owned.update((r,w));raise RuntimeError("owned failure")
        for fd in (r,w):
            with self.assertRaises(OSError) as caught:os.fstat(fd)
            self.assertEqual(caught.exception.errno,errno.EBADF)

    def test_child_rejects_wrong_object_even_when_descriptor_valid(self):
        with tempfile.TemporaryDirectory(prefix="linux015-identity-test-") as directory:
            first=Path(directory)/"a";second=Path(directory)/"b";first.write_bytes(b"A");second.write_bytes(b"A")
            stat=first.stat();fd=os.open(second,os.O_RDONLY)
            try:self.assertEqual(child_probe.inspect(fd,stat.st_dev,stat.st_ino),{"state":"wrong_object","bytes_hex":None,"inheritable":None})
            finally:os.close(fd)

    def test_positive_read_on_closed_descriptor_is_error_not_eof(self):
        r,w=os.pipe();os.close(r);os.close(w)
        with self.assertRaises(OSError) as caught:os.read(r,1)
        self.assertEqual(caught.exception.errno,errno.EBADF)

    def test_cleanup_attempts_every_reference_after_first_close_error(self):
        r,w=os.pipe();real_close=os.close;calls=[]
        def injected(fd):
            calls.append(fd);real_close(fd)
            if len(calls)==1:raise OSError(errno.EIO,"injected after-release close failure")
        with patch.object(lab.os,"close",injected):
            with self.assertRaises(OSError) as caught:
                with lab.descriptors() as (owned,close):owned.update((r,w))
        self.assertEqual(caught.exception.errno,errno.EIO)
        self.assertEqual(set(calls),{r,w});self.assertEqual(len(calls),2)
        for fd in (r,w):
            with self.assertRaises(OSError) as bad:os.fstat(fd)
            self.assertEqual(bad.exception.errno,errno.EBADF)

    def test_parent_postfork_close_failure_still_reaps_owned_child(self):
        real_pipe=os.pipe;real_close=os.close;real_fork=os.fork;real_reap=lab.reap_pid
        endpoints=[];children=[];reaps=[];injected=[False];owner=os.getpid()
        def pipe():
            result=real_pipe();endpoints.extend(result);return result
        def fork():
            pid=real_fork()
            if pid>0:children.append(pid)
            return pid
        def close(fd):
            real_close(fd)
            if os.getpid()==owner and fd==endpoints[-1] and not injected[0]:
                injected[0]=True;raise OSError(errno.EIO,"injected parent writer close failure")
        def reap(pid,*args,**kwargs):
            reaps.append(pid);return real_reap(pid,*args,**kwargs)
        with tempfile.TemporaryDirectory(prefix="linux015-fork-failure-") as directory:
            with patch.object(lab.os,"pipe",pipe),patch.object(lab.os,"fork",fork),patch.object(lab.os,"close",close),patch.object(lab,"reap_pid",reap):
                with self.assertRaises(OSError) as caught:lab.fork_probe(directory)
        self.assertEqual(caught.exception.errno,errno.EIO);self.assertEqual(len(children),1);self.assertEqual(reaps,children)
        with self.assertRaises(ChildProcessError):os.waitpid(children[0],os.WNOHANG)
        for fd in endpoints:
            with self.assertRaises(OSError) as bad:os.fstat(fd)
            self.assertEqual(bad.exception.errno,errno.EBADF)

    def test_bash_open_readable_eof_is_distinct_from_closed_read(self):
        with tempfile.TemporaryDirectory(prefix="linux015-bash-close-negative-") as directory:
            for closed in (False,True):
                script="exec {fd}<> report.txt\n"+("exec {fd}<&-\n" if closed else "")+'if IFS= read -r -u "$fd" row; then status=0; else status=$?; fi\nprintf "status=%s\\n" "$status"\n'
                result=subprocess.run(["/bin/bash","--noprofile","--norc","-c",script],cwd=directory,env=lab.ENV,capture_output=True,timeout=3)
                self.assertEqual(result.returncode,0);self.assertEqual(result.stdout,b"status=1\n")
                if closed:self.assertIn(b"invalid file descriptor: Bad file descriptor",result.stderr)
                else:self.assertEqual(result.stderr,b"")

    def test_unknown_fault_rejected_before_pipe_acquisition(self):
        with self.assertRaises(ValueError):lab.pipe_probe(fault="arbitrary_command")


if __name__=="__main__":unittest.main(verbosity=2)
