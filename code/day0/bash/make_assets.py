"""Regenerate authored templates and drill source files; never execute a learner answer."""
from pathlib import Path
import json
BASE=Path(__file__).resolve().parent
HEADER='#!/usr/bin/env bash\nset -Eeuo pipefail\n'
templates={
'launcher': '''here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
exec bash "$here/launch_v2.sh" "$@"
''',
'watcher': '''# Poll a local regular log with a bounded deadline and capped backoff.
(($# == 3)) || { echo 'Usage: watcher.sh FILE FIXED_TEXT SECONDS' >&2; exit 64; }
[[ $3 =~ ^[1-9][0-9]{0,3}$ ]] || exit 64
start=$SECONDS; delay=1
until grep -Fq -- "$2" "$1" 2>/dev/null; do
    remaining=$(( $3 - (SECONDS - start) ))
    ((remaining > 0)) || exit 124
    nap=$delay; ((nap <= remaining)) || nap=$remaining
    sleep "$nap"
    if ((delay < 8)); then delay=$((delay * 2)); fi
done
printf 'matched\\n'
''',
'remote_one_shot': '''# Preview by default; remote login shell must understand Bash %q quoting.
mode=${1:---dry-run}; shift || :
host=${1:-example-host}; shift || :
[[ $host =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || exit 64
(($#)) || set -- printf '%s\\n' 'hello remote'
printf -v remote '%q ' "$@"
if [[ $mode == --execute ]]; then
    exec ssh -o BatchMode=yes -o ConnectTimeout=5 "$host" "$remote"
elif [[ $mode == --dry-run ]]; then printf 'remote source: %s\\n' "$remote"
else exit 64; fi
''',
'nohup_job': '''# Demonstration children only. The PID identifies our child, never a pattern.
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)
course_out=${BASH_COURSE_OUT:-$root/work/day0/bash}
mkdir -p "$course_out/tmp"
d=$(mktemp -d "$course_out/tmp/nohup.XXXXXX")
trap 'rm -rf -- "$d"' EXIT
nohup bash -c 'read -r value || printf "stdin EOF\\n"' </dev/null >"$d/log" 2>&1 &
pid=$!; wait "$pid"; cat "$d/log"
''',
'sweep_resume': '''here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
exec bash "$here/sweep_v2.sh" "$@"
''',
'idempotent_setup': '''# No packages: demonstrate a repeatable desired-state operation.
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)
course_out=${BASH_COURSE_OUT:-$root/work/day0/bash}
mkdir -p "$course_out/tmp"
mkdir -p "$course_out/setup-demo"
if [[ ! -f $course_out/setup-demo/config ]]; then
    printf 'threads=4\\n' > "$course_out/setup-demo/config"
fi
cat "$course_out/setup-demo/config"
''',
'sync_dry_run': '''# Local fixture only; no delete flag; arbitrary filenames retained.
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)
course_out=${BASH_COURSE_OUT:-$root/work/day0/bash}
mkdir -p "$course_out/tmp"
d=$(mktemp -d "$course_out/tmp/sync.XXXXXX")
trap 'rm -rf -- "$d"' EXIT
mkdir "$d/src" "$d/dst"; printf 'evidence\\n' > "$d/src/a b"
rsync -ani -- "$d/src/" "$d/dst/"
[[ ! -e $d/dst/'a b' ]]
''',
'lock_wrapper': '''# CPU demonstration lock; do not substitute it for the machine GPU lock.
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)
course_out=${BASH_COURSE_OUT:-$root/work/day0/bash}
mkdir -p "$course_out/tmp"
(($#)) || set -- printf 'locked CPU demo\\n'
exec flock -w 2 "$course_out/demo.lock" timeout --kill-after=1 5 "$@"
''',
'report': '''printf '# Bash practice report\\n\\n'
printf 'Host: %s\\n' "$(hostname)"
cat <<'REPORT'
Question: did argument boundaries survive?
Evidence: attach the drill check output.
Limitation: a passing fixture is not a proof for every input.
REPORT
''',
'scheduled': '''# Invoke from cron or a systemd service with an absolute script path.
export PATH=/usr/bin:/bin
export LC_ALL=C OMP_NUM_THREADS=4
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)
cd "$root"
exec bash code/day0/bash/launch_v2.sh --dry-run -r scheduled -- /usr/bin/printf '%s\\n' 'scheduled demo'
''',
'pool': '''# Fixed CPU jobs demonstrate wait -n -p ownership and failure aggregation.
[[ ${1:-2} =~ ^[1-9][0-9]?$ ]] || exit 64
limit=${1:-2}; failed=0
declare -A live=()
# Invoked indirectly by EXIT.
# shellcheck disable=SC2329
cleanup() {
    local pid
    for pid in "${!live[@]}"; do kill "$pid" 2>/dev/null || :; done
    for pid in "${!live[@]}"; do wait "$pid" 2>/dev/null || :; done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
reap() {
    local done_pid rc
    if wait -n -p done_pid "${!live[@]}"; then rc=0; else rc=$?; fi
    [[ -n ${done_pid:-} ]] || return "$rc"
    unset 'live[$done_pid]'
    ((rc == 0)) || failed=1
}
for value in 1 2 3 4 5; do
    bash -c 'sleep 0.02; exit 0' &
    live[$!]=$value
    if ((${#live[@]} >= limit)); then reap; fi
done
while ((${#live[@]})); do reap; done
printf 'pool failures=%s\\n' "$failed"
exit "$failed"
'''}
for name, body in templates.items():
    p=BASE/'templates'/f'{name}.sh'; p.write_text(HEADER+body); p.chmod(0o755)
# A drill's task and executable checker share its numbered .sh file.
# stdout/status oracles live in checks.py independently of these solutions.
D=[]
def add(task, body, why): D.append({'task':task,'body':body,'why':why})
add('Print the basename of the repository path in $REPO.', 'printf "%s\\n" "${REPO##*/}"', 'Parameter trimming removes the longest prefix ending in slash.')
add('Print each supplied argument on its own line, preserving blanks, spaces and stars.', 'printf "%s\\n" "$@"', 'Quoted at-sign preserves the argument vector, including empty fields.')
add('Print the argument count only.', 'printf "%s\\n" "$#"', 'Count before joining; text cannot reliably recover original argument boundaries.')
add('Print the final positional argument; at least one is supplied.', 'printf "%s\\n" "${!#}"', 'The final parameter number is itself expanded by indirection.')
add('Print first argument, defaulting to runs/36 when unset or empty.', 'printf "%s\\n" "${1:-runs/36}"', 'The colon makes the default apply to empty as well as unset.')
add('Print each checkpoint argument with its final .pt suffix removed.', 'for file in "$@"; do printf "%s\\n" "${file%.pt}"; done', 'Suffix matching leaves internal .pt text unchanged.')
add('Read the exact contents of the supplied filename, which may contain spaces and a star.', 'cat -- "$1"', 'Quoting prevents splitting and globbing; -- ends option parsing.')
add('Print the supplied path basename without an external basename command.', 'printf "%s\\n" "${1##*/}"', 'The longest slash-terminated prefix is the directory component.')
add('Uppercase the supplied run label.', 'printf "%s\\n" "${1^^}"', 'Case conversion is Bash syntax, with locale fixed by the checker.')
add('Print characters at zero-based offset 2, length 3, from argument one.', 'printf "%s\\n" "${1:2:3}"', 'A substring is an expansion, not a subprocess.')
add('Replace every slash in a run name with a dash.', 'v=$1; printf "%s\\n" "${v//\\//-}"', 'The first escaped slash is a literal pattern slash.')
add('Print the length of argument one.', 'printf "%s\\n" "${#1}"', 'The test uses ASCII so bytes and characters coincide.')
add('Create an array from arguments; append --cpu; print one element per line.', 'a=("$@"); a+=(--cpu); printf "%s\\n" "${a[@]}"', 'An array represents argv without a second parser.')
add('Print the last array element after assigning arguments to an array.', 'a=("$@"); printf "%s\\n" "${a[-1]}"', 'Negative array indices are available on this Bash runtime.')
add('Sort unique run labels received as newline-delimited stdin.', 'sort -u', 'Sorting makes equal records adjacent and -u suppresses duplicates.')
add('Count all text records from stdin, including a final nonempty unterminated record.', 'n=0; while IFS= read -r line || [[ -n $line ]]; do n=$((n+1)); done; printf "%s\\n" "$n"', 'Do not lose the final assigned fragment when read returns EOF status.')
add('Read stdin preserving spaces and backslashes; wrap each record in angle brackets.', 'while IFS= read -r line || [[ -n $line ]]; do printf "<%s>\\n" "$line"; done', 'Empty IFS and read -r protect distinct data properties.')
add('Print decimal value of one to six ASCII digits, or exit 64 with empty stdout.', '[[ $1 =~ ^[0-9]{1,6}$ ]] || exit 64; printf "%s\\n" "$((10#$1))"', 'From prereq/linux/assessments/01_bash.md question 5: validate before arithmetic.')
add('Print yes when the argument names a regular file, otherwise no.', 'if [[ -f $1 ]]; then echo yes; else echo no; fi', 'File tests answer a property question at the instant they run.')
add('Classify .json/.jsonl as metrics, .log/.txt as text, otherwise other.', 'case $1 in *.json|*.jsonl) echo metrics;; *.log|*.txt) echo text;; *) echo other;; esac', 'Case patterns are globs, not regular expressions.')
add('Accept exactly run-N with one or more digits; print the digits; else exit 64.', '[[ $1 =~ ^run-([0-9]+)$ ]] || exit 64; printf "%s\\n" "${BASH_REMATCH[1]}"', 'Anchors require the whole string to match.')
add('Print even decimal integers in arguments; inputs are 0..99 without leading zeros.', 'for n in "$@"; do if ((n % 2 == 0)); then printf "%s\\n" "$n"; fi; done', 'Control flow observes arithmetic status, not an output string.')
add('Parse -n NAME with getopts and print NAME; reject missing/unknown options with 64.', 'name=; while getopts ":n:" opt; do case $opt in n) name=$OPTARG;; *) exit 64;; esac; done; shift "$((OPTIND-1))"; [[ -n $name && $# == 0 ]] || exit 64; printf "%s\\n" "$name"', 'A leading colon lets the parser handle both error types deliberately.')
add('Print remaining positional arguments after shifting the first two.', 'shift 2; if (($#)); then printf "%s\\n" "$@"; fi', 'Check zero arguments because printf with only a format still prints once.')
add('Define a function with a local label=inner; print inner, then unchanged outer.', 'label=outer; f() { local label=inner; printf "%s\\n" "$label"; }; f; printf "%s\\n" "$label"', 'A local binding shadows the caller variable for this call.')
add('A producer prints partial and returns 7. Publish nothing and return its status.', 'produce() { printf partial; return 7; }; if value=$(produce); then printf "%s\\n" "$value"; else rc=$?; exit "$rc"; fi', 'From assessment questions 9/11: data is provisional until producer success.')
add('Send data newline to stdout and note newline to stderr.', 'printf "data\\n"; printf "note\\n" >&2', 'Data and diagnostics form separate interfaces.')
add('Capture statuses of a 7 | 3 | 0 pipeline immediately; print the three codes.', 'set +e; (exit 7) | (exit 3) | (exit 0); codes=("${PIPESTATUS[@]}"); printf "%s\\n" "${codes[*]}"', 'From assessment question 7: save the status vector before any command overwrites it.')
add('Print parent after a subshell assigns label=child.', 'label=parent; (label=child; : "$label"); printf "%s\\n" "$label"', 'A child state change cannot propagate into the parent shell.')
add('Print changed after a brace group assigns label=changed.', 'label=parent; { label=changed; }; printf "%s\\n" "$label"', 'Grouping alone does not create a child environment.')
add('Launch an owned child exiting 7, wait for it, then exit with exactly its status.', '(exit 7) & pid=$!; if wait "$pid"; then exit 0; else exit "$?"; fi', 'A successful background launch does not establish successful completion.')
add('On exit 7, print cleanup to stderr with an EXIT trap and preserve status 7.', 'trap \'rc=$?; printf "cleanup\\n" >&2; exit "$rc"\' EXIT; exit 7', 'From assessment question 10: capture status at entry to cleanup.')
add('Use mapfile to count newline-delimited stdin records.', 'mapfile -t rows; printf "%s\\n" "${#rows[@]}"', 'mapfile creates one array element per record, not per word.')
add('Read three colon-delimited fields from argument one; print each on its own line.', 'IFS=: read -r a b c <<< "$1"; printf "%s\\n" "$a" "$b" "$c"', 'A command-local IFS does not change later argument splitting.')
add('Read lines on descriptor 3 from a supplied file; print their count.', 'exec 3<"$1"; n=0; while IFS= read -r line <&3 || [[ -n $line ]]; do n=$((n+1)); done; exec 3<&-; printf "%s\\n" "$n"', 'A descriptor is an open connection, independent of its original pathname.')
add('Filter real L40S log stdin to lines beginning step and print their step numbers.', "awk '$1==\"step\" {print $2}'", 'Use the declared field schema instead of extracting every number.')
add('Print mean and maximum loss to four decimal places from real L40S log stdin.', "awk '$1==\"step\" {n++; s+=$4; if(n==1 || $4>m)m=$4} END {if(n) printf \"%.4f %.4f\\n\",s/n,m; else exit 65}'", 'The first observation initializes maximum; zero is not an implicit data point.')
add('Print the final tok/s value from real L40S log stdin.', "awk '{for(i=2;i<=NF;i++) if($i==\"tok/s\") v=$(i-1)} END {print v}'", 'Match the unit, then take its preceding field.')
add('Use jq to print the smallest val_loss from metrics JSONL stdin.', "jq -s 'map(.val_loss) | min'", 'JSON is parsed structurally; whitespace in serialization does not matter.')
add('Print the number of Bash fenced blocks in the real command log supplied as argument.', "awk '/^```bash$/ {n++} END {print n+0}' \"$1\"", 'Count commands as fenced entries, not physical lines.')
add('Print the number of Bash blocks containing a literal pipe character in the command log.', "awk '/^```bash$/ {inside=1; has=0; next} /^```$/ && inside {n+=has; inside=0} inside && index($0,\"|\") {has=1} END {print n+0}' \"$1\"", 'This measures text occurrence, not parsed pipeline operators.')
add('List basenames of *.json files directly inside the supplied directory; sorted; no output when empty.', 'shopt -s nullglob; for p in "$1"/*.json; do printf "%s\\n" "${p##*/}"; done | sort', 'nullglob turns a missing match into zero words.')
add('Count files directly inside a supplied directory using NUL-framed find output.', 'n=0; while IFS= read -r -d "" p; do n=$((n+1)); done < <(find "$1" -maxdepth 1 -type f -print0); printf "%s\\n" "$n"', 'NUL framing supports newlines in filenames; producer status needs a separate policy.')
add('Print IDs common to two newline-delimited files, sorted and unique.', 'comm -12 <(sort -u -- "$1") <(sort -u -- "$2")', 'comm requires the same sort convention on both streams.')
add('Print sha256 digest only for a supplied ordinary filename.', 'sha256sum -- "$1" | cut -d " " -f 1', 'The fixture has no backslash/newline; checksum output escaping is a separate protocol.')
add('Replace every textual loss= with val= in stdin using sed.', "sed 's/loss=/val=/g'", 'The g flag affects all matches in each input record.')
add('Count each first whitespace-delimited word in stdin, output word then count sorted by word.', "awk 'NF {n[$1]++} END {for(k in n) print k,n[k]}' | sort", 'Associative keys aggregate records; sorting makes output deterministic.')
add('Build run-YYYYMMDD-seedN from two validated arguments (date text, digits); else exit 64.', '[[ $1 =~ ^[0-9]{8}$ && $2 =~ ^[0-9]{1,6}$ ]] || exit 64; printf -v name "run-%s-seed%s" "$1" "$2"; printf "%s\\n" "$name"', 'This validates representation, not calendar validity; declare that limit.')
add('Copy argv unchanged through a wrapper function to a JSON-printing Python child.', 'forward() { "$REPO/.venv/bin/python" -c \'import json,sys; print(json.dumps(sys.argv[1:]))\' "$@"; }; forward "$@"', 'Provenance: assessment question 1 and mini-shell argv tests; verify the actual child boundary.')
add('Run the owned bounded-pool template with limit 2 and preserve its result.', 'bash "$REPO/code/day0/bash/templates/pool.sh" 2', 'Fluency includes reading the pool and explaining child ownership, not merely invoking it.')
assert len(D)==50
for i,d in enumerate(D,1):
    nn=f'{i:02}'
    checker=BASE/'drills'/f'{nn}.sh'
    checker.write_text(HEADER+f'# TASK: {d["task"]}\n# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.\n'+f'# REASON: {d["why"]}\n'+'''base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
'''+f'exec "$repo/.venv/bin/python" "$base/checks.py" {i} "${{1:?candidate script path required}}"\n')
    solution=BASE/'drills'/'solutions'/f'{nn}.sh'
    solution.write_text('#!/usr/bin/env bash\n# '+d['why']+'\n'+d['body']+'\n')
    checker.chmod(0o755); solution.chmod(0o755)
(BASE/'drills'/'index.json').write_text(json.dumps(D,indent=2)+'\n')
