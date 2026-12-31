"""Execute the chapter's explicit CPU-only examples; retain source and raw output."""
from pathlib import Path
import os, shutil, subprocess, sys, json, hashlib
ROOT=Path(__file__).resolve().parents[3]
# Reader evidence goes to work/day0/bash/evidence. The author names a tracked folder as the one argument.
OUT=ROOT/'work/day0/bash/evidence'
PINNED=ROOT/'work/day0/bash/shellcheck-v0.11.0/shellcheck'
EX={}
def add(key,command): EX[key]=command
add('host','hostname; uname -m; bash --version | head -n 1; tmux -V')
add('stages',r'''set -x; echo {a,b}{1,2}; echo ~; v='red blue'; printf '<%s>\n' "$v"; printf '%s\n' "$(printf child)"; echo $((2**10)); IFS=:; v='a:b c'; printf '<%s>\n' $v; echo *.nothing; set +x''')
add('alias',"bash --noprofile --norc -O expand_aliases -c $'alias p=printf\\np \"alias=%s\\\\n\" yes'")
add('history',r'''bash --noprofile --norc -c 'set -o history; history -s "printf one two"; history -p "!!" "!$" "!*" "^one^ONE"' ''')
add('readline',r'''bash --noprofile --norc -c 'bind -l 2>/dev/null | grep -E "^(beginning-of-line|end-of-line|reverse-search-history|yank)$"' ''')
add('completion',r'''for tool in git docker uv; do if command -v "$tool" >/dev/null; then printf '%s executable present\n' "$tool"; else printf '%s absent\n' "$tool"; fi; done; for file in /usr/share/bash-completion/completions/git /usr/share/bash-completion/completions/docker; do if [[ -f $file ]]; then printf '%s present\n' "$file"; else printf '%s absent\n' "$file"; fi; done''')
add('navigation',r'''(cd code; pushd day0 >/dev/null; printf '%s\n' "${PWD##*/}"; popd >/dev/null; printf '%s\n' "${PWD##*/}"; cd - >/dev/null; printf '%s\n' "${OLDPWD##*/}"); printf '%s\n' last_argument; printf '%s\n' "$_"''')
add('quoting',r'''d=$(mktemp -d work/day0/bash/tmp/quote.XXXXXX); (cd "$d"; touch 'loss best*' 'loss best1' best1; v='loss best*'; printf 'unquoted:\n'; printf '<%s>\n' $v; printf 'quoted:\n'; printf '<%s>\n' "$v"); rm -rf -- "$d"''')
add('atstar',r'''set -- 'red blue' '' '*'; printf '@:\n'; printf '<%s>\n' "$@"; printf '*:\n'; printf '<%s>\n' "$*"; printf 'unquoted star:\n'; (set -f; printf '<%s>\n' $*)''')
add('heredoc',r'''v=Spark
cat <<EOF
expanded: $v
EOF
cat <<'EOF'
literal: $v
EOF''')
add('subquote',r'''p='runs/36/sweep-lr0.001-s0/metrics.jsonl'; printf 'records=%s\n' "$(wc -l < "$p")"; bash -c 'bash -c "printf \"%s\\n\" \"\$1\"" inner "$1"' outer 'a b*' ''')
add('params',r'''unset v; printf 'default=%s\n' "${v:-cpu}"; : "${v:=spark}"; printf 'assigned=%s alternate=%s length=%s\n' "$v" "${v:+present}" "${#v}"; p=runs/36/best.pt; printf '%s %s %s\n' "${p##*/}" "${p%/*}" "${p%.pt}"; printf '%s %s %s\n' "${p/runs/logs}" "${v^^}" "${v:1:3}"; name=v; printf '%s\n' "${!name}"; RUN_A=1; RUN_B=2; printf '%s\n' "${!RUN_@}"''')
add('arrays',r'''a=('lr 1' '' '*'); a+=(done); printf 'n=%s last=%s\n' "${#a[@]}" "${a[-1]}"; printf '<%s>\n' "${a[@]:1:2}"; declare -A rate=([spark]=1 [cloud]=4); printf 'cloud=%s\n' "${rate[cloud]}"; mapfile -t rows < runs/36/sweep-lr0.001-s0/metrics.jsonl; printf 'records=%s\n' "${#rows[@]}"; IFS=: read -r -a parts <<< 'host:22'; printf '%s\n' "${parts[@]}"''')
add('declare',r'''declare -i n=2; n+=3; declare -r label=Spark; declare -x COURSE_VISIBLE=yes; bash -c 'printf "export=%s\n" "$COURSE_VISIBLE"'; printf -v name 'run-%s-%03d' "$label" "$n"; printf '%s\n' "$name"; printf '%q\n' 'a b*'; let 'n+=1'; ((n+=1)); printf 'n=%s\n' "$n"''')
add('tests',r'''x=run-007; if [[ $x == run-* && $x =~ ^run-([0-9]+)$ ]]; then printf 'digits=%s\n' "${BASH_REMATCH[1]}"; fi; [[ 10 < 2 ]]; printf 'string-status=%s\n' "$?"; ((10 < 2)); printf 'integer-status=%s\n' "$?"; [[ -f runs/36/sweep_summary.json ]]; printf 'file-status=%s\n' "$?"''')
add('loops',r'''n=0; printf 'a\nb\n' | while IFS= read -r line; do n=$((n+1)); done; printf 'pipe=%s\n' "$n"; while IFS= read -r line; do n=$((n+1)); done < <(printf 'a\nb\n'); printf 'redirect=%s\n' "$n"; for ((i=0;i<3;i++)); do ((i==1)) && continue; printf 'i=%s\n' "$i"; done; shopt -s nullglob; a=(runs/36/*.nothing); printf 'matches=%s\n' "${#a[@]}"''')
add('select',r'''PS3='choose> '; select word in inspect quit; do printf 'selected=%s\n' "$word"; break; done <<< 1''')
add('scope',r'''label=outer; change() { label=changed; }; f() { local label=local; change; printf 'function=%s\n' "$label"; }; f; (label=child); printf 'parent=%s\n' "$label"; fact() { if (($1 <= 1)); then printf 1; else printf '%s' "$(( $1 * $(fact "$(($1-1))") ))"; fi; }; printf 'factorial=%s\n' "$(fact 5)"''')
add('lookup',r'''source code/day0/bash/lib.sh; type -t log; type -t printf; type -t if; command printf 'builtin still allowed\n'; builtin printf 'explicit builtin\n'; (enable -n printf; type -t printf); hash -r; hash -t cat 2>/dev/null || printf 'cat not cached\n'; f() { printf 'exported function\n'; }; export -f f; bash -c f; declare -f f''')
add('fds',r'''d=$(mktemp -d work/day0/bash/tmp/fd.XXXXXX); emit() { printf 'DATA\n'; printf 'NOTE\n' >&2; }; emit >"$d/both" 2>&1; emit 2>&1 >"$d/data"; printf 'both:\n'; cat "$d/both"; printf 'data:\n'; cat "$d/data"; exec 3<"$d/data"; IFS= read -r line <&3; exec 3<&-; printf 'fd3=%s\n' "$line"; rm -rf -- "$d"''')
add('pipestatus',r'''set -o pipefail; (exit 7) | (exit 3) | cat; observed=("$?" "${PIPESTATUS[@]}"); printf 'aggregate and stages: %s\n' "${observed[*]}"; diff <(printf 'a\nb\n') <(printf 'a\nb\n'); printf 'diff status=%s\n' "$?"''')
add('tee',r'''d=$(mktemp -d work/day0/bash/tmp/tee.XXXXXX); (exec > >(tee "$d/log") 2>&1; logger=$!; printf 'stdout\n'; printf 'stderr\n' >&2; exec 1>&- 2>&-; wait "$logger"); printf 'saved lines='; wc -l < "$d/log"; rm -rf -- "$d"''')
add('fifo',r'''d=$(mktemp -d work/day0/bash/tmp/fifo.XXXXXX); mkfifo "$d/pipe"; cat <"$d/pipe" & pid=$!; printf 'fifo message\n' >"$d/pipe"; wait "$pid"; rm -rf -- "$d"''')
add('xargs',r'''printf '%s\0' 'a b' '*' '' | xargs -0 -n 1 -P 1 printf '<%s>\n'; printf 'runA\nrunB\n' | xargs -I{} printf 'inspect %s\n' '{}' ''')
add('optional',r'''for cmd in parallel unbuffer checkbashisms stdbuf script; do if command -v "$cmd" >/dev/null; then printf '%s present\n' "$cmd"; else printf '%s absent\n' "$cmd"; fi; done''')
add('jobs',r'''v=parent; (v=child; printf 'subshell=%s\n' "$v"); { v=group; }; printf 'parent=%s\n' "$v"; (exit 7) & pid=$!; if wait "$pid"; then :; else printf 'child status=%s\n' "$?"; fi; bash -c 'trap "printf cleanup\\\\n" EXIT; exit 3'; printf 'trap status=%s\n' "$?"; kill -l TERM; timeout 0.05 sleep 1; printf 'timeout status=%s\n' "$?"''')
add('pool','bash code/day0/bash/templates/pool.sh 2')
add('strict',r'''bash -e -c 'i=0; ((i++)); echo unreachable'; printf 'increment status=%s\n' "$?"; bash -e -c 'f() { false; echo continued; }; if f; then echo function-success; fi' ''')
add('trace',r'''PS4='+ ${BASH_SOURCE}:${LINENO}: ' bash -x code/day0/bash/launch_v2.sh --dry-run -r trace -- printf '%s\n' 'a b' ''')
add('trace_excerpt', EX['trace'].rstrip() + ' 2>&1 | tail -n 12')
add('xtracefd',r'''d=$(mktemp -d work/day0/bash/tmp/trace.XXXXXX); (exec 8>"$d/trace"; BASH_XTRACEFD=8; PS4='+ demo: '; set -x; printf 'data only\n'; set +x); cat "$d/trace"; rm -rf -- "$d"''')
add('debug',r'''f() { caller 0; }; f; (trap 'printf "DEBUG before: %s\n" "$BASH_COMMAND"' DEBUG; printf 'body\n'; trap - DEBUG)''')
add('performance',r'''TIMEFORMAT='%R seconds'; printf '10000 substitutions: '; time for ((i=0;i<10000;i++)); do x=$(printf x); done; printf '10000 builtins: '; time for ((i=0;i<10000;i++)); do printf -v x '%s' x; done; printf 'last=%s\n' "$x"''')
add('portable',r'''dash -c 'a=(x)' 2>&1; printf 'dash array status=%s\n' "$?"; checkbashisms -f code/day0/bash/launch_v2.sh 2>&1 | head -n 9''')
add('auditlab','bash prereq/linux/labs/01_bash/record_audit.sh prereq/linux/labs/01_bash/sample.tsv')
add('drills','bash code/day0/bash/drill.sh --all-solutions | tail -n 2')
add('launcher','bash code/day0/bash/launch_v2.sh --dry-run -r fluency -t 5 -- printf "%s\\n" "a b"')
add('sweep','bash code/day0/bash/sweep_v2.sh --dry-run --cpu-demo --steps 20 -- 1e-3 3e-4')
add('orchestrate','bash code/day0/bash/orchestrate_v2.sh --host example-host --dry-run')
# The thirty questions are kept as actual one-line commands, not hidden helper calls.
Q=[
('How many historical command entries exist?',r'''grep -c '^## [0-9]' runs/28b_session_commands.md'''),
('How many fenced commands contain a pipe character?',r'''awk '/^```bash$/ {inside=1; has=0; total++; next} /^```$/ && inside {pipes+=has; inside=0} inside && index($0,"|") {has=1} END {printf "blocks=%d pipe-text=%d without=%d\n",total,pipes,total-pipes}' runs/28b_session_commands.md'''),
('Which first words occur most often? (First physical line per entry.)',r'''awk '/^```bash$/ {getline; print $1}' runs/28b_session_commands.md | sort | uniq -c | sort -nr | head -n 8'''),
('What is the best validation loss in each sweep directory?',r'''for f in runs/36/sweep-*/metrics.jsonl; do printf '%s\t' "${f%/*}"; jq -s 'map(.val_loss) | min' "$f"; done'''),
('Which sweep has the lowest recorded best loss?',r'''jq -r 'min_by(.best_val) | [.name,.best_val] | @tsv' runs/36/sweep_summary.json'''),
('What is final cumulative throughput by L40S world size?',r'''for n in 1 2 4; do awk -v n="$n" '{for(i=2;i<=NF;i++) if($i=="tok/s") v=$(i-1)} END {print n,v}' "runs/multigpu/ddp-$n.txt"; done'''),
('What are the mean and maximum sampled world-one losses?',r'''awk '$1=="step" {n++; s+=$4; if(n==1 || $4>m)m=$4} END {printf "samples=%d mean=%.4f max=%.4f\n",n,s/n,m}' runs/multigpu/ddp-1.txt'''),
('Which lines record H100 step timing?',r'''grep -nE 's/step|tok/s' runs/h100/session.log | head -n 4'''),
('How many sampled step lines are in each L40S file?',r'''grep -c '^step ' runs/multigpu/ddp-{1,2,4}.txt'''),
('What context surrounds the multigpu completion marker?',r'''grep -n -B 1 -A 1 -F ':: done ===' runs/multigpu/session.log'''),
('Which archived L40S text files contain a throughput unit?',r'''grep -l -w 'tok/s' runs/multigpu/ddp-*.txt'''),
('What are the ten largest files under runs, excluding this active course output?',r'''find runs -path runs/day0_bash -prune -o -type f -printf '%s\t%p\0' | sort -z -nr | head -z -n 10 | tr '\0' '\n' ''') ,
('Which existing tutorial chapters lack a Next line?',r'''grep -L '^Next:' tutorial/*.md | sort'''),
('Which JSON keys are present in the first metrics record?',r'''head -n 1 runs/36/sweep-lr0.001-s0/metrics.jsonl | jq -r 'keys[]' ''') ,
('How many validation records are present per sweep?',r'''wc -l runs/36/sweep-*/metrics.jsonl'''),
('What is the last validation record?',r'''tail -n 1 runs/36/sweep-lr0.001-s0/metrics.jsonl | jq -c '{step,val_loss}' ''') ,
('What do the records after the first two say?',r'''tail -n +3 runs/36/sweep-lr0.001-s0/metrics.jsonl | jq -r '[.step,.val_loss] | @tsv' ''') ,
('How do I align step and validation columns?',r'''jq -r '[.step,.val_loss] | @tsv' runs/36/sweep-lr0.001-s0/metrics.jsonl | column -t'''),
('What loss values does the plain-text world-one log contain?',r'''sed -nE 's/^step +([0-9]+) loss ([0-9.]+).*/step=\1 loss=\2/p' runs/multigpu/ddp-1.txt'''),
('What is the mean of every world-one JSON training loss?',r'''jq '[.[].loss] | add/length' runs/multigpu/ddp-1.json'''),
('What unique section banners occur near the H100 run start?',r'''grep '^===' runs/h100/session.log | head -n 5 | sed 's/===//g' ''') ,
('What GPU name is recorded, without rereading a live GPU?',r'''grep -oP "name='\K[^']+" runs/multigpu/ddp-1.txt'''),
('Which sample steps are shared by world one and world four?',r'''comm -12 <(awk '$1=="step" {print $2}' runs/multigpu/ddp-1.txt | sort) <(awk '$1=="step" {print $2}' runs/multigpu/ddp-4.txt | sort)'''),
('Can I compare sampled losses side by side?',r'''paste <(awk '$1=="step" {print $2,$4}' runs/multigpu/ddp-1.txt) <(awk '$1=="step" {print $4}' runs/multigpu/ddp-4.txt)'''),
('Can I join the logs on step rather than line position?',r'''join <(awk '$1=="step" {print $2,$4}' runs/multigpu/ddp-1.txt | sort -k1,1) <(awk '$1=="step" {print $2,$4}' runs/multigpu/ddp-4.txt | sort -k1,1)'''),
('What are the metric file sizes in human units?',r'''find runs/36 -name metrics.jsonl -type f -exec stat -c '%s %n' {} + | sort -n | head -n 4 | numfmt --field=1 --to=iec'''),
('How many command-log lines are not tags?',r'''grep -v '^\*tags:' runs/28b_session_commands.md | wc -l'''),
('What UTC date is one week after this archived session?',r'''date -u -d '2026-10-06 +7 days' '+%F' ''') ,
('How many nonempty words are in the world-one log?',r'''tr -s '[:space:]' '\n' < runs/multigpu/ddp-1.txt | sed '/^$/d' | wc -l'''),
('How large is world-four speedup, computed from the final log samples?',r'''a=$(awk '/tok\/s/ {for(i=2;i<=NF;i++) if($i=="tok/s") v=$(i-1)} END {print v}' runs/multigpu/ddp-1.txt); b=$(awk '/tok\/s/ {for(i=2;i<=NF;i++) if($i=="tok/s") v=$(i-1)} END {print v}' runs/multigpu/ddp-4.txt); printf 'scale=3; %s/%s\n' "$b" "$a" | bc''')]
for i,(title,cmd) in enumerate(Q,1): add(f'q{i:02}',cmd)
# Template smoke commands get their own paste-ready transcripts.
for name,args in [('launcher','-- printf hello'),('watcher',"runs/multigpu/session.log ':: done ===' 1"),('remote_one_shot',''),('nohup_job',''),('sweep_resume','--cpu-demo -- 1e-3'),('idempotent_setup',''),('sync_dry_run',''),('lock_wrapper',''),('report',''),('scheduled',''),('pool','2')]:
    add('template_'+name,f'bash code/day0/bash/templates/{name}.sh {args}'.strip())
add('extra_tools',r'''seq 1 3; seq 1 3 | shuf | sort -n; printf 'b\na\na\n' | sort -u; printf 'key:17\n' | cut -d: -f2; printf 'ab\n' | sed -e 'y/ab/AB/' -e 's/./[&]/g'; diff <(printf a) <(printf a); printf 'same=%s\n' "$?"''')
add('research',r'''awk '/^```bash$/ {inside=1; has=0; total++; next} /^```$/ && inside {n[has]++; inside=0} inside && index($0,"|") {has=1} END {printf "category\tentries\npipe character\t%d\nno pipe character\t%d\ntotal\t%d\n",n[1],n[0],total}' runs/28b_session_commands.md''')
# Quote puzzles use each exact expression as its own reproducible command.
PUZZLES=[r'''v='a b'; printf '<%s>\n' "$v"''',r'''v='a b'; printf '<%s>\n' $v''',r'''v='*'; printf '%s\n' '$v' ''',r'''printf '<%s>\n' $'a\tb' ''',r'''set -- a 'b c'; printf '<%s>\n' "$@"''',r'''set -- a 'b c'; printf '<%s>\n' "$*"''',r'''x='one; echo two'; printf '%s\n' "$x"''',r'''printf '%s\n' "$(printf 'x\n\n')"''',r'''v='a b'; printf '%s\n' "$(printf '<%s>' "$v")"''',r'''printf '%s\n' 'loss=2.5' | sed 's/loss=\(.*\)/value=\1/' ''',r'''printf '%s\n' '-n' | grep -- '-n' ''',r'''bash -c 'printf "<%s>\n" "$1"' tag 'a b' ''']
for i,cmd in enumerate(PUZZLES,1): add(f'puzzle{i:02}',cmd)

def shellcheck_tool(pinned=PINNED):
    """The pinned v0.11.0 binary when it was unpacked, otherwise the shellcheck on PATH, otherwise None."""
    if Path(pinned).exists(): return str(pinned)
    return shutil.which('shellcheck')

def collect(out=OUT,examples=None,tool=None):
    out=Path(out); examples=EX if examples is None else examples
    out.mkdir(parents=True,exist_ok=True)
    env={**os.environ,'LC_ALL':'C','OMP_NUM_THREADS':'4','PYTHONDONTWRITEBYTECODE':'1'}
    env.pop('BASH_ENV',None)
    for key,cmd in examples.items():
        p=subprocess.run(['bash','--noprofile','--norc','-c',cmd],cwd=ROOT,env=env,
                stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=45)
        record={'command':cmd,'output':p.stdout,'returncode':p.returncode}
        (out/f'{key}.json').write_text(json.dumps(record,indent=2)+'\n')
    (out/'questions.json').write_text(json.dumps(Q,indent=2)+'\n')
    files=sorted((ROOT/'code/nvidia').rglob('*.sh'))
    tool=tool or shellcheck_tool()
    if tool is None:
        print(f'captured {len(examples)} examples; ShellCheck is absent, so no scan was written. '
              "The author's receipt is runs/day0_bash/evidence/shellcheck-nvidia.txt")
        return
    version=subprocess.run([tool,'--version'],text=True,capture_output=True).stdout
    version=next((line.split(':',1)[1].strip() for line in version.splitlines() if line.startswith('version:')),'unknown')
    p=subprocess.run([tool,'-f','json',*map(str,files)],cwd=ROOT,text=True,capture_output=True)
    (out/'shellcheck-nvidia.json').write_text(p.stdout)
    findings=json.loads(p.stdout)
    lines=[f'ShellCheck {version}: {len(files)} scripts, {len(findings)} findings, exit {p.returncode}']
    for f in findings:
        name=Path(f["file"]); name=name.relative_to(ROOT) if name.is_absolute() else name
        lines.append(f'{name}:{f["line"]}: SC{f["code"]} {f["level"]}: {f["message"]}')
    (out/'shellcheck-nvidia.txt').write_text('\n'.join(lines)+'\n')
    manifest={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (out/'script-hashes.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(f'captured {len(examples)} examples; scanned {len(files)} NVIDIA scripts')
if __name__=='__main__': collect(*(ROOT/a for a in sys.argv[1:2]))
