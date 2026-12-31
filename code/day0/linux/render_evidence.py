#!/usr/bin/env python3
"""Author tool: replace {{name}} evidence placeholders in the Linux mastery chapter with exact captured excerpts.

The evidence is the tracked author record in runs/day0_linux/ (one <name>.json per capture).
Name another folder with --evidence. The reader's work/day0/linux/ is never read.
"""
import argparse,json,pathlib,re
ROOT=pathlib.Path(__file__).resolve().parents[3]
EVIDENCE='runs/day0_linux'
CHAPTER='tutorial/00_linux_mastery.md'

def block(name,evidence=ROOT/EVIDENCE,link='../'+EVIDENCE):
 """The chapter text for one capture: a link to its JSON, the command, the output, the status."""
 d=json.loads((pathlib.Path(evidence)/f'{name}.json').read_text())
 lines=d['output'].splitlines()
 if name=='performance': selected=lines[:12]+[x for x in lines if x.startswith(('/proc/pressure/','some ','full '))]
 elif name=='packages': selected=lines[:17]+lines[-11:]
 else: selected=lines # long paths must stay exact
 excerpt=selected!=lines
 text='\n'.join(selected)
 return (f"**[run on the Spark]** {'Selected complete lines; full command/output' if excerpt else 'Exact output'}: [{name}.json]({link}/{name}.json).\n\n"
         f"```bash\n{d['command']}\n```\n\n```output\n{text}\n```\n\n"
         f"Recorded command status: `{d['status']}`.\n")

def render(text,evidence=ROOT/EVIDENCE,link='../'+EVIDENCE):
 return re.sub(r'\{\{([a-z_]+)\}\}',lambda m:block(m.group(1),evidence,link),text)

def main(argv=None):
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--evidence',default=EVIDENCE,help='folder of <name>.json captures, relative to the repository root')
 parser.add_argument('--chapter',default=CHAPTER,help='file with {{name}} placeholders; it is rewritten only when one is present')
 args=parser.parse_args(argv)
 chapter=ROOT/args.chapter
 before=chapter.read_text(); after=render(before,ROOT/args.evidence,'../'+pathlib.Path(args.evidence).as_posix())
 if after!=before: chapter.write_text(after)
 print('words',len(after.split()),'placeholders replaced' if after!=before else 'no placeholders; file unchanged')

if __name__=='__main__': main()
