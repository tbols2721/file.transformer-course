"""Author tool: render measured transcripts into the course template; never fabricate output.

Reads the tracked author evidence in runs/day0_bash/evidence (--evidence names another folder) and writes
work/day0/bash/rendered_course.md. The lesson tutorial/00_bash_fluency.md was edited by hand after its last
render, so this script rewrites it only when --out names it.
"""
from pathlib import Path
import argparse,json,re
ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'code/day0/bash'
EVIDENCE='runs/day0_bash/evidence'
DEFAULT_OUT='work/day0/bash/rendered_course.md'
E=ROOT/EVIDENCE
def transcript(key):
    d=json.loads((E/f'{key}.json').read_text())
    output=d['output'].rstrip('\n')
    suffix=''
    if not output: suffix='\nNo output; observed exit status '+str(d['returncode'])+'.\n'
    return '**[run on the Spark]**\n\n```bash\n'+d['command'].strip()+'\n```\n\n```text\n'+output+'\n```\n'+suffix

def source_table(path,rows):
    text=[f'**[{path}](../{path})** — physical lines in the inspected source.','', '| Lines | Read it as |','|---|---|']
    for lines,explain in rows: text.append(f'| {lines} | {explain} |')
    return '\n'.join(text)
# Every physical line, including comments/blank separators, is covered in order.
sections=[]
sections.append(source_table('runs/codex_launch.sh',[
('1','Select Bash.'),('2–3','Document usage and intended background behavior.'),('4','Enable errexit, nounset, pipeline failure.'),('5','Require a job argument.'),('6','Change to the repository relative to this script.'),('7','Resolve executable or choose a fallback pathname.'),('8','Explain model-selection intent.'),('9','Choose a default through case patterns.'),('10','Honor an explicit model override.'),('11','Begin job-to-path dispatch.'),('12–29','Each arm chooses PROMPT and OUT; interpolated arms reuse the validated job pattern.'),('30','Reject an unknown job with status two.'),('31','Close case.'),('32','Create the output directory before redirecting.'),('33–35','Start the CLI with quoted executable/model/output arguments and fixed options.'),('36','Print the background PID; this reports launch, not eventual success.')]))
# Actual launcher ends 36? inspect tool lines below; rows adjusted based actual.
sections.append(source_table('code/nvidia/sweep_lr.sh',[
('1','Select Bash.'),('2–9','Document workload, usage, locking, and outputs.'),('10','Enable three strict-mode options.'),('11','Blank separator.'),('12','Default steps; tolerate shift failure when no arguments were supplied.'),('13','Preserve remaining arguments as an array.'),('14','Supply defaults only for an empty array.'),('15','Blank separator.'),('16','Assume a home-relative repo path.'),('17','Change directory.'),('18','Source the venv activation script in this shell.'),('19','Export CPU-thread limit.'),('20','Request unbuffered Python output.'),('21','Blank separator.'),('22','Capture a timestamp as text.'),('23','Build a dated sweep directory name.'),('24','Create it.'),('25','Name the summary file.'),('26','Blank separator.'),('27','Describe partial-result reporting.'),('28','Install ERR/INT diagnostics; printing alone is not a termination policy.'),('29','Blank separator.'),('30','Write the header through tee.'),('31','Iterate one preserved LR argument at a time.'),('32','Build that run output path.'),('33','Announce it.'),('34–36','Explain lock, timeout, logging, and failure handling.'),('37','Begin a pipeline condition with lock acquisition and timeout.'),('38–39','Supply quoted training arguments; merge stderr and tee into a per-LR log.'),('40','Extract the final best-loss phrase; parser assumes this text exists.'),('41','Append the success summary.'),('42','Enter failure branch.'),('43','Read first pipeline status before a later command replaces it.'),('44','Close conditional.'),('45','Finish loop.'),('46','Print the summary; previous failed runs do not automatically make final exit nonzero.')]))
sections.append(source_table('runs/brev/orchestrate_l40s.sh',[
('1','Select Bash.'),('2–3','Document an already provisioned cloud instance.'),('4','Enable nounset and pipefail, but deliberately no errexit.'),('5','Assign executable, instance name, and log path.'),('6','Change directory without an explicit checked branch.'),('7','Redirect the shell through asynchronous tee; unquoted LOG can split.'),('8','Announce waiting.'),('9','Enumerate readiness attempts using seq.'),('10','Capture the matching status line and display it.'),('11','Break on running; otherwise sleep.'),('12','End loop without proving readiness on exhaustion.'),('13','Refresh SSH configuration and inspect hosts.'),('14','Store a multi-argument SSH invocation as one string.'),('15','Retry connectivity; loop exhaustion still continues.'),('16','Announce syncing.'),('17','Rsync source with exclusions; string splitting constructs SSH arguments.'),('18','Announce launch.'),('19','Send remote source containing nohup, redirects, and background execution.'),('20','Begin completion polling.'),('21','Sleep between probes.'),('22','Look for the done marker; it can be stale.'),('23','Probe process-name text; a matching command is not durable job identity.'),('24','Display recent log progress.'),('25','End polling without distinguishing all timeout paths.'),('26','Announce result retrieval.'),('27','Rsync results back with cache/checkpoint exclusions.'),('28','List retrieved files.'),('29','Announce completion while the cloud instance remains running.')]))

def render():
    src=(BASE/'course.template.md').read_text()
    src=re.sub(r'\{\{ex:([^}]+)\}\}',lambda m:transcript(m[1]),src)
    src=src.replace('{{puzzles}}','\n\n'.join(f'**Puzzle {n}.**\n\n'+transcript(f'puzzle{n:02}') for n in range(1,13)))
    questions=json.loads((E/'questions.json').read_text())
    src=src.replace('{{questions}}','\n\n'.join(f'**{n}. {title}**\n\n'+transcript(f'q{n:02}') for n,(title,_) in enumerate(questions,1)))
    names=['launcher','watcher','remote_one_shot','nohup_job','sweep_resume','idempotent_setup','sync_dry_run','lock_wrapper','report','scheduled','pool']
    src=src.replace('{{templates}}','\n\n'.join(f'**[{name}.sh](../code/day0/bash/templates/{name}.sh)**\n\n'+transcript('template_'+name) for name in names))
    src=src.replace('{{dissections}}','\n\n'.join(sections))
    scan=json.loads((E/'scan-command.json').read_text())
    src=src.replace('{{shellcheck}}','**[run on the Spark]**\n\n```bash\n'+scan['command']+'\n```\n\n```text\n'+(E/'shellcheck-nvidia.txt').read_text().rstrip()+'\n```\n\nThe full analyzer JSON and command statuses are retained beside this transcript. The displayed summary is formatted by the evidence collector from those findings.\n')
    d=json.loads((BASE/'drills/index.json').read_text())
    # A compact ladder index, with each task available in its own file.
    src=src.replace('{{drill_index}}', '| Drills | Focus |\n|---|---|\n| 1–5 | basename, argv, count, final argument, defaults |\n| 6–10 | suffixes, hostile paths, basename, case, substring |\n| 11–15 | replacement, length, arrays, final element, unique sort |\n| 16–20 | EOF, whitespace, decimal validation, files, case |\n| 21–25 | regex groups, parity, getopts, shift, scope |\n| 26–30 | failed producer, channels, PIPESTATUS, subshell, group |\n| 31–35 | wait, cleanup, mapfile, IFS, descriptor input |\n| 36–40 | steps, loss statistics, throughput, JSON minimum, command blocks |\n| 41–45 | pipe census, globs, NUL filenames, set intersection, checksum |\n| 46–50 | substitution, grouped counts, run names, argv through Python, pool |')
    src=src.replace('{{tests}}','**[run on the Spark]**\n\n```bash\nOMP_NUM_THREADS=4 .venv/bin/python -B -m pytest code/day0/bash/test_bash_course.py -q -o cache_dir=work/day0/bash/pytest-cache\n```\n\n```text\n'+pytest_transcript()+'\n```')
    src='\n'.join(re.sub(r'`[^`]*`',lambda m:m[0].replace('|',r'\|'),line) if line.startswith('|') else line for line in src.split('\n'))
    assert '{{' not in src
    return src

def pytest_transcript():
    saved=E.parent/'pytest.txt'
    return saved.read_text().rstrip() if saved.exists() else f'(no saved test transcript: {saved.name} is absent beside the evidence folder)'

def main(argv=None):
    global E
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence',default=EVIDENCE,help='folder of <key>.json transcripts, relative to the repository root')
    parser.add_argument('--out',default=DEFAULT_OUT,help='file to write, relative to the repository root')
    args=parser.parse_args(argv)
    E=ROOT/args.evidence
    src=render()
    out=ROOT/args.out
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(src)
    print(f'wrote {args.out}; words (whitespace count, including code/output): {len(src.split())}')
if __name__=='__main__': main()
