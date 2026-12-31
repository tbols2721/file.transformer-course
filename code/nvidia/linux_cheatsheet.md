# Linux + SSH cheat sheet for remote GPU work (Chapter 27)

**Getting there**
| | |
|---|---|
| `ssh spark` | log in (alias from `~/.ssh/config`) |
| `ssh spark 'nvidia-smi'` | run one command, come back |
| `ssh -t spark tmux attach -t NAME` | re-attach to a running job |
| `ssh -L 8888:localhost:8888 spark` | tunnel: laptop:8888 → Spark:8888 |
| `ssh-keygen -t ed25519` · `ssh-copy-id user@host` | make a key · install it |
| `ssh-add ~/.ssh/id_ed25519` · `ssh-add -l` | unlock key once per session · list |
| `ssh-keygen -R HOST` | forget a host key (after a reinstall) |

**Moving files**
| | |
|---|---|
| `scp file spark:~/dir/` · `scp spark:~/x.log .` | copy one file up · down |
| `rsync -azvh --exclude .venv src/ spark:~/dst/` | mirror a tree (`-n` = dry run) |
| `code/nvidia/sync.sh --dry-run` | this tutorial's sync |

**Looking around**
| | |
|---|---|
| `pwd` · `ls -la` · `cd -` | where am I · everything, long · go back |
| `find . -name '*.log' -mmin -60` | files changed in the last hour |
| `du -sh ~/.cache/* \| sort -h` | what eats disk · `df -h /` free space |
| `cat`/`less`/`head -n 20`/`tail -n 20` | read · page · first · last lines |
| `tail -f run.log` | follow a growing log (Ctrl-C to stop) |
| `grep -n 'val' run.log` · `grep -r 'def rope' code/` | search · recursively |
| `wc -l` · `sort -n` · `uniq -c` · `cut -d' ' -f3` | count · sort · dedupe · columns |
| `man rsync` · `rsync --help` · `type cd` | manuals |

**Shell**
| | |
|---|---|
| `cmd > out.txt 2>&1` · `>>` | stdout+stderr to file · append |
| `cmd \| tee out.txt` | see it AND save it |
| `a && b` · `a \|\| b` · `echo $?` | b if a succeeded · if a failed · last exit code |
| `export HF_HOME=/data/hf` · `VAR=x cmd` | set for this shell · for one command |
| `echo $PATH` · `which python` | where commands are found |
| `history` · Ctrl-R · `!!` | search old commands · repeat last |
| `'single'` keeps `$` literal; `"double"` expands it | quoting |
| `*.py` `?` `{a,b}` `~` | globs expand BEFORE the command runs |

**Processes**
| | |
|---|---|
| `htop` (F10 quits) · `top` · `uptime` | live view · load average |
| `ps aux \| grep train` · `pgrep -af train` | find a process |
| `kill PID` · `kill -9 PID` · `pkill -f train_gpt` | polite stop · force · by name |
| `cmd &` · `jobs` · `fg` · Ctrl-Z · `bg` | background · list · foreground · pause · resume |
| `nohup cmd > run.log 2>&1 &` | survive logout (no tmux) |
| `nvidia-smi` · `nvidia-smi -l 2` · `watch -n 1 nvidia-smi` | GPU · every 2 s |
| `nvidia-smi --query-compute-apps=pid,used_memory --format=csv` | who is on the GPU |
| `free -g` · `lsof -i :8888` · `nice -n 10 cmd` | RAM · who owns a port · lower priority |

**tmux** (prefix = Ctrl-b, release, then the key)
| | |
|---|---|
| `tmux new -s NAME` · `tmux ls` · `tmux attach -t NAME` | new · list · attach |
| Ctrl-b **d** · Ctrl-b **c** · Ctrl-b **n**/**p** · Ctrl-b **0-9** | detach · new window · next/prev · jump |
| Ctrl-b **%** · Ctrl-b **"** · Ctrl-b arrows · Ctrl-b **x** | split V · split H · move · close pane |
| Ctrl-b **[** then PgUp/arrows, **q** to leave | scroll back |
| `tmux kill-session -t NAME` | stop everything in it |

**Editors**
| | |
|---|---|
| nano: Ctrl-O save, Ctrl-X exit, Ctrl-W find, Ctrl-K cut line | |
| vim: `i` insert, Esc, `:wq` save+quit, `:q!` quit no save, `/word` find, `u` undo | |
| `sed -i 's/lr=1e-3/lr=3e-4/' cfg.py` | edit in place without opening |

**Permissions** (`ls -l`: `-rwxr-x---` = type, owner rwx, group r-x, others ---)
| | |
|---|---|
| `chmod +x script.sh` · `chmod 600 ~/.ssh/id_ed25519` · `chmod 700 ~/.ssh` | |
| `ln -s /data/big ~/data` | symlink |
