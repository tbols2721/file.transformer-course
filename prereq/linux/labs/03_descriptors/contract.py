"""Independent literal fixture expectations; no expectation derived from probe output."""
import json
from pathlib import Path
import re

EXPECTED_STDOUT = b"err-B\ncombined=out-A,err-A\nstdout-only=out-B\nallocated=alpha,beta\nclosed=yes\n"
DATA_X={"state":"data","bytes_hex":"58"}
DATA_Y={"state":"data","bytes_hex":"59"}
EOF={"state":"eof","bytes_hex":""}
BLOCK={"state":"would_block","bytes_hex":None}
EXPECTED = {
 "offsets":{"same_file_identity":True,"reads_hex":["4142","4344","4142"],"offsets_after_three_reads":[4,4,2],
            "duplicate_after_original_close_hex":"4546","duplicate_eof_hex":"","reopened_next_hex":"4344"},
 "flags":{"default_inheritable":[False,False,False],"after_set_original_inheritable":[True,False,False],"append_status_after_set_duplicate":[True,True,False]},
 "fork":{"before_inheritable":False,"child_read_hex":"4142","parent_inheritable":False,"parent_offset":2,"parent_next_hex":"4344","child_returncode":0,"reaped":True},
 "exec":{
  "noninherit_close_false":{"state":"closed","bytes_hex":None,"inheritable":None,"parent_offset":0,"parent_inheritable":False,"child_returncode":0,"reaped":True},
  "inherit_close_false":{"state":"fixture","bytes_hex":"41","inheritable":True,"parent_offset":1,"parent_inheritable":True,"child_returncode":0,"reaped":True},
  "inherit_close_true":{"state":"closed","bytes_hex":None,"inheritable":None,"parent_offset":0,"parent_inheritable":True,"child_returncode":0,"reaped":True},
  "noninherit_pass_explicit":{"state":"fixture","bytes_hex":"41","inheritable":True,"parent_offset":1,"parent_inheritable":False,"child_returncode":0,"reaped":True}},
 "pipe_drained":{"first_read":DATA_X,"second_read":DATA_Y,"before_close":BLOCK,"after_child_close":EOF,"ready":"written","closed":"closed","child_returncode":0,"reaped":True},
 "pipe_retained":{"first_read":DATA_X,"second_read":DATA_Y,"before_close":BLOCK,"after_child_close":BLOCK,"after_spare_close":EOF,"ready":"written","closed":"closed","child_returncode":0,"reaped":True},
 "pipe_buffered":{"first_read":DATA_X,"before_close":None,"after_child_close":DATA_Y,"after_drain":EOF,"ready":"written","closed":"closed","child_returncode":0,"reaped":True},
 "bad_control":{"failure":"rejected_control","stdout_hex":"","stderr_hex":b"unexpected close command\n".hex(),"child_returncode":2,"reaped":True},
 "missing_ack":{"failure":"missing_acknowledgement","child_returncode":-9,"reaped":True},
 "spawn_failure":{"failure":"spawn_error","child_launched":False}
}


def exact(a,b):
    return json.dumps(a,sort_keys=True,separators=(",",":"),allow_nan=False)==json.dumps(b,sort_keys=True,separators=(",",":"),allow_nan=False)


def validate_observations(value):
    if type(value) is not dict or set(value)!=set(EXPECTED)|{"bash"}:
        raise ValueError("wrong observation keys")
    if not exact({key:value[key] for key in EXPECTED},EXPECTED):
        raise ValueError("fixed native observation mismatch or wrong JSON types")
    bash=value["bash"]
    if type(bash) is not dict or set(bash)!={"returncode","stdout_hex","stderr_hex"}:
        raise ValueError("wrong Bash evidence shape")
    if type(bash["returncode"]) is not int or bash["returncode"]!=0 or bash["stdout_hex"]!=EXPECTED_STDOUT.hex():
        raise ValueError("wrong Bash status or bytes")
    if type(bash["stderr_hex"]) is not str or not re.fullmatch(r"(?:[0-9a-f]{2})+",bash["stderr_hex"]):
        raise ValueError("missing or invalid expected Bash diagnostic bytes")
    diagnostic=bytes.fromhex(bash["stderr_hex"])
    prefix=str(Path(__file__).resolve().parent/"bash_fixtures.sh").encode()
    if not re.fullmatch(re.escape(prefix)+rb": line 13: read: [0-9]+: invalid file descriptor: Bad file descriptor\n",diagnostic):
        raise ValueError("wrong expected Bash closure diagnostic")
