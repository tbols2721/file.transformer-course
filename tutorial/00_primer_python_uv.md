# Day 0 primer: Python, uv and virtual environments

> **Time:** ~90 min · **You need:** your x86 workstation (called “the laptop” here), a terminal, this repository and its existing `.venv`; internet for the scratch install; SSH access for the read-only Spark check · **Deep dive:** Chapter 4 §§4.2–4.4, Chapter 29 §§29.3–29.9, Chapter 28b §28b.6. · notebook: [notebooks/nb00p_python_uv.ipynb](../notebooks/nb00p_python_uv.ipynb)

Your first goal is to make one small program run with the Python you intended, and to explain where its packages came from. **Python** is this tutorial’s programming language. An **interpreter** executes its instructions. Choosing among installed interpreters is part of running an experiment.

Spend the first half on everyday commands, thirty minutes on the guided sequence, then make a measurement and check your understanding. Keep any error message: it identifies the failure more precisely than “Python is broken.”

**[run here]** means on the laptop in `/home/learner/Research/file.transformer`, unless a different directory is stated. **[run on the Spark]** means executed remotely on `learner@192.0.2.11` inside `~/file.transformer`. **[expected]** marks instructions not executed by the author. Recorded versions and timings are observations from this authoring session; your output can differ. The scratch environment moved from `runs/day0/venv-demo` to `work/day0/venv-demo` after that session; the path strings inside the pasted outputs were updated to match the commands on 2026-12-08, after a rerun in a scratch copy confirmed them. Full commands, working directories, exit codes and unabridged outputs are in `transcripts_p0b.json` (local/historical artifact omitted).

On the laptop, use `cd /home/learner/Research/file.transformer` before starting. On the Spark, the repository is `~/file.transformer`. This tutorial calls the workstation the “laptop”; that name identifies where to work even though the machine is an x86 workstation. A **CPU** is the general-purpose processor. Everything here uses the CPU. Nothing here asks Python to use the graphics processor.

## 1. Mental model

> ```text
> terminal command
>     → shell searches PATH, or uses the path you typed
>     → chosen Python interpreter
>     → its package directories + your source files
>     → instructions run; printed result returns to the terminal
> ```
>
> **One-sentence model:** The interpreter you launch determines which installed packages your program can import.
>
> **Misconception:** “Activating a venv starts a special Python process that all terminals now share.” Activation edits the current shell's search path; each invocation starts its own process.
>
> **One-command proof:** print the interpreter path and whether its package prefix differs from its base interpreter's prefix.

**[run here]**

```bash
.venv/bin/python -c 'import sys; print(sys.executable); print(sys.prefix != sys.base_prefix)'
```

**[run here; observed output]**

```text
/home/learner/Research/file.transformer/.venv/bin/python
True
```

A **shell** is the program that interprets terminal commands. **PATH** is its ordered list of directories to search for executable names. A **virtual environment**, abbreviated **venv**, is a directory with an interpreter entry point and separate installed packages. A **package** is reusable software installed for Python; a **module** is a unit of Python code you can load with `import`. Many packages contain multiple modules.

The boolean value `True` in the proof says this interpreter is running as a venv. `sys` is a standard-library module: software supplied with Python itself. `sys.executable` reports the running interpreter, `sys.prefix` its environment location, and `sys.base_prefix` the underlying Python installation. The venv depends on that underlying installation; it is not a whole independent operating system.

Activation prepends the venv's `bin` directory to PATH. Writing `.venv/bin/python` directly avoids that lookup and works without activation. The spelling `python` alone does not promise a particular version or environment. First ask “which executable?” Then ask “which package?” This order saves you from installing the right package into the wrong Python. Python's [venv documentation](https://docs.python.org/3/library/venv.html) describes this isolation, activation and why environments should be recreated rather than copied.

## 2. The 20 things you will use every day

Each compact entry gives a job, a command actually run, its recorded output, and one trap. Commands that create the scratch venv or install packages belong to the guided sequence below; do them in order once. Read the catalogue first instead of creating the same directory twice. Long output blocks are verbatim excerpts where explicitly marked.

### 1. Check the Python 3 installation

Ask the system interpreter for its version. A version identifies a release, not a path.

**[run here]**

```bash
python3 --version
```

**[run here; observed output]**

```text
Python 3.13.5
```

**Gotcha:** This checks `python3`, not necessarily the project interpreter. If it is missing, stop and use Chapter 28b §28b.6 to arrange a user-space interpreter; do not replace the operating system Python.

### 2. Run a small expression with `-c`

The `-c` option executes the following string as Python source code. `print` writes a value to standard output, the stream normally displayed in your terminal.

**[run here]**

```bash
python3 -c 'print("Python runs code, not shell commands")'
```

**[run here; observed output]**

```text
Python runs code, not shell commands
```

**Gotcha:** Shell quotes must keep the entire Python program in one argument. Do not type shell commands such as `cd` inside the Python string.

### 3. Identify the interpreter

Use the explicit project path when correctness depends on the environment. This also works from a nonactivated shell.

**[run here]**

```bash
.venv/bin/python -c 'import sys; print(sys.executable); print(sys.prefix != sys.base_prefix)'
```

**[run here; observed output]**

```text
/home/learner/Research/file.transformer/.venv/bin/python
True
```

**Gotcha:** A successful version check alone does not establish which package directory will be searched.

### 4. Identify uv

`uv` manages Python environments and installs packages. It is a separate executable, not an alternative Python language.

**[run here]**

```bash
uv --version
```

**[run here; observed output]**

```text
uv 0.12.23 (x86_64-unknown-linux-gnu)
```

**Gotcha:** Do not assume the Spark has the same uv path; Chapter 28b measures its `/snap/bin/uv` installation.

### 5. Create a scratch environment

Create the disposable directory using the existing laptop interpreter. `--seed` adds pip, the package installer needed for the pip demonstration (`uv venv --help`: “Install seed packages (one or more of: `pip`, `setuptools`, and `wheel`) into the virtual environment”).

**[run here]**

```bash
test ! -e work/day0/venv-demo && uv venv work/day0/venv-demo --python .venv/bin/python --seed
```

**[run here; observed output]**

```text
Using CPython 3.13.5 interpreter at: .venv/bin/python
Creating virtual environment with seed packages at: work/day0/venv-demo
 + pip==26.2.1
Activate with: source work/day0/venv-demo/bin/activate
```

**Gotcha:** The `test ! -e` guard refuses an existing directory. If it stops, inspect the directory; never substitute the shared `.venv` as the scratch destination.

### 6. Activate, prove, deactivate

`source` executes the activation script in the current shell. `command -v` shows the executable selected by the updated PATH.

**[run here]**

```bash
source work/day0/venv-demo/bin/activate
command -v python
python -c 'import sys; print(sys.prefix != sys.base_prefix)'
deactivate
```

**[run here; observed output]**

```text
/home/learner/Research/file.transformer/work/day0/venv-demo/bin/python
True
```

**Gotcha:** Activation affects only this shell. The `deactivate` function restores it; a second terminal retains its own PATH.

### 7. Install into a named interpreter

Install NumPy, the array library, and pytest, the test runner, into the scratch environment. An explicit `--python` makes the destination visible.

How to run the tests, on a laptop or on the Spark under the GPU lock: [`code/README.md`](../code/README.md).

**[run here]**

```bash
uv pip install --python work/day0/venv-demo/bin/python numpy pytest
```

**[run here; observed output]**

```text
Using Python 3.13.5 environment at: work/day0/venv-demo
Resolved 6 packages in 254ms
Downloading pygments (1.2MiB)
Downloading numpy (15.9MiB)
 Downloaded pygments
 Downloaded numpy
Prepared 6 packages in 410ms
Installed 6 packages in 10ms
 + iniconfig==2.3.0
 + numpy==2.5.3
 + packaging==26.3
 + pluggy==1.6.0
 + pygments==2.21.0
 + pytest==9.1.1
```

**Gotcha:** A download needs network access. Do not add `--system` to bypass an environment error; fix the target instead. `--system` installs into the system Python, and `--python` installs into the environment of the interpreter you name ([from docs](https://docs.astral.sh/uv/pip/environments/)).

### 8. Run a script

A **script** is a saved source file. This one prints versions, multiplies square arrays and times the multiplication.

**[run here]**

```bash
OMP_NUM_THREADS=4 work/day0/venv-demo/bin/python code/day0/first_python.py
```

**[run here; observed output]**

```text
python=3.13.5 numpy=2.5.3
executable=/home/learner/Research/file.transformer/work/day0/venv-demo/bin/python
OMP_NUM_THREADS=4
size median_ms first_cell
100 0.015570 13.381691
```

**Gotcha:** Run from the repository root so the relative `code/day0/first_python.py` path exists.

### 9. Use `python -m`

`-m` runs an importable module as a program. Here pytest runs through the chosen project interpreter.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -m pytest -q code/day0/test_day0.py
```

**[run here; observed output, 2026-10-06 — the count grows as primers add tests]**

```text
........................................................................ [ 86%]
...........                                                              [100%]
83 passed in 1.33s
```

**Gotcha:** `-m pytest` requires pytest installed in that interpreter. This command runs one file, not the whole repository suite.

### 10. Use the Python REPL

A **REPL** reads an expression, evaluates it, prints its result, and loops. This pipe supplies input to an interactive Python session reproducibly.

**[run here]**

```bash
printf '2 + 3
exit()
' | .venv/bin/python -i 2>&1
```

**[run here; observed output]**

```text
Python 3.13.5 (main, Aug 10 2026, 12:06:59) [GCC 14.2.0] on linux
Type "help", "copyright", "credits" or "license" for more information.
>>> 5
>>>
```

**Gotcha:** At an ordinary `python` prompt, type only `2 + 3` and `exit()`. The `>>>` prompt is output, not source code.

### 11. Use IPython for exploration

**IPython** is an enhanced interactive Python shell with inspection and completion. The measured command uses the existing project installation.

**[run here]**

```bash
.venv/bin/python -m IPython --no-banner --quick -c 'print(sum([1, 2, 3]))'
```

**[run here; observed output — the two warning lines appear only in the author's sandbox; you should see just `6`]**

```text
/home/learner/Research/file.transformer/.venv/lib/python3.13/site-packages/IPython/paths.py:60: UserWarning: IPython dir '/home/learner/.ipython' is not a writable location, using a temp directory.
  warn("IPython dir '{}' is not a writable location,"
6
```

**Gotcha:** (author's sandbox only) The authoring sandbox could not write its usual IPython directory, so IPython used a temporary one. On a normal workstation this warning does not appear. If you ever see one like it, the printed result still succeeded; do not follow warnings into system permission changes.

### 12. Import and locate a package

`import numpy` loads the NumPy module. `__file__` reveals where the loaded code lives.

**[run here]**

```bash
.venv/bin/python -c 'import numpy; print(numpy.__version__); print(numpy.__file__)'
```

**[run here; observed output]**

```text
2.5.3
/home/learner/Research/file.transformer/.venv/lib/python3.13/site-packages/numpy/__init__.py
```

**Gotcha:** A local file named `numpy.py` can hide the installed package. Name your own script for its task, such as `first_python.py`.

### 13. Inspect the import search path

`sys.path` is the ordered list Python searches for modules. `repr` prints a representation that makes the empty string visible.

**[run here]**

```bash
.venv/bin/python -c 'import sys; print(repr(sys.path[0])); print(sys.path[-1])'
```

**[run here; observed output]**

```text
''
/home/learner/Research/file.transformer/.venv/lib/python3.13/site-packages
```

**Gotcha:** For `-c`, the empty first entry means the current directory ([from docs](https://docs.python.org/3/using/cmdline.html#cmdoption-c)). A file script normally starts with its script directory, so import behavior can differ.

### 14. List packages with pip

`python -m pip list` lists installed distributions in that interpreter. A **distribution** is the installable bundle with a name and version.

**[run here]**

```bash
work/day0/venv-demo/bin/python -m pip list
```

**[run here; observed output — the WARNING line is from the author's sandbox only]**

```text
WARNING: The directory '/home/learner/.cache/pip' or its parent directory is not owned or is not writable by the current user. The cache has been disabled. Check the permissions and owner of that directory. If executing pip with sudo, you should use sudo's -H flag.
Package   Version
--------- -------
iniconfig 2.3.0
numpy     2.5.3
packaging 26.3
pip       26.2.1
pluggy    1.6.0
Pygments  2.21.0
pytest    9.1.1
```

**Gotcha:** (author's sandbox only) A pip cache warning like this one is not a failed package list. The warning mentions sudo generically; this tutorial does not use it.

### 15. List packages with uv

`uv pip list --python ...` inspects the named environment without activating it. Compare the package names against the pip list.

**[run here]**

```bash
uv pip list --python work/day0/venv-demo/bin/python
```

**[run here; observed output]**

```text
Using Python 3.13.5 environment at: work/day0/venv-demo
Package   Version
--------- -------
iniconfig 2.3.0
numpy     2.5.3
packaging 26.3
pip       26.2.1
pluggy    1.6.0
pygments  2.21.0
pytest    9.1.1
```

**Gotcha:** uv can inspect an environment without pip inside it. uv and pip are distinct tools even though their subcommand names resemble each other.

### 16. Write a requirements file

A `requirements.txt`-style file declares packages to install, one requirement per line ([from docs](https://pip.pypa.io/en/stable/reference/requirements-file-format/)). Here a separate demo file pins the versions observed during authoring.

**[run here]**

```bash
.venv/bin/python -c 'from pathlib import Path; p=Path("work/day0/requirements-demo.txt"); p.write_text("numpy==2.5.3\npytest==9.1.1\n"); print(p.read_text(), end="")'
```

**[run here; observed output]**

```text
numpy==2.5.3
pytest==9.1.1
```

**Gotcha:** Do not overwrite this repository’s real `requirements.txt` with the tiny demonstration. It omits the dependencies needed by later chapters.

### 17. Install from requirements

`-r` reads the requirement lines from a file. The target remains the same scratch interpreter.

**[run here]**

```bash
uv pip install --python work/day0/venv-demo/bin/python -r work/day0/requirements-demo.txt
```

**[run here; observed output]**

```text
Using Python 3.13.5 environment at: work/day0/venv-demo
Checked 2 packages in 0.36ms
```

**Gotcha:** An exact version pin records a package choice; it does not record hardware, inputs or all numerical settings. If entry 7 installed a newer release than a pin (it installs the newest release of the day), this command replaces it instead of printing `Checked`: a rerun on 2026-12-08 **[run here]** printed `- pytest==9.2.0` then `+ pytest==9.1.1`.

### 18. Limit CPU worker threads

An **environment variable** is a named string passed to a process. The assignment before this command sets `OMP_NUM_THREADS` only for that invocation.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -c 'import os; print(os.environ["OMP_NUM_THREADS"])'
```

**[run here; observed output]**

```text
4
```

**Gotcha:** It requests a limit from libraries using OpenMP, a parallel execution interface ([from docs](https://www.openmp.org/spec-html/5.0/openmpse50.html)). Not every numerical backend obeys it; another backend may require its own thread setting.

### 19. Ask the script for help

A **command-line argument** is a value supplied after the executable or script name. Our script documents its size and repetition arguments.

**[run here]**

```bash
.venv/bin/python code/day0/first_python.py --help
```

**[run here; observed output]**

```text
usage: first_python.py [-h] [--sizes SIZES [SIZES ...]] [--repeats REPEATS]

A reproducible, CPU-only first Python measurement (no files are written).

options:
  -h, --help            show this help message and exit
  --sizes SIZES [SIZES ...]
  --repeats REPEATS
```

**Gotcha:** Pass sizes as separate integers after `--sizes`; do not pass a Python list with brackets.

### 20. Check syntax without running the calculation

**Syntax** is the grammar of the language. `compile` checks that the saved source can be parsed; this command writes no compiled file.

**[run here]**

```bash
.venv/bin/python -c 'from pathlib import Path; p=Path("code/day0/first_python.py"); compile(p.read_text(), str(p), "exec"); print("syntax OK")'
```

**[run here; observed output]**

```text
syntax OK
```

**Gotcha:** Syntax success does not prove that imports exist, calculations are correct or command arguments are valid.

### Choosing Python in your editor

**VS Code** is an editor that can run and debug Python. A **debugger** pauses a program so you can inspect values. **[expected; GUI selection unverified]** With the Python extension available, open the command palette, choose “Python: Select Interpreter”, and select `/home/learner/Research/file.transformer/.venv/bin/python` for this repo. After changing it, open a fresh terminal and print `sys.executable` using entry 3. For the disposable lab you can select the scratch interpreter temporarily, but restore the project interpreter before deleting the scratch environment. In a remote Spark window select `/home/learner/file.transformer/.venv/bin/python`; a laptop path cannot select a Spark executable. See [VS Code’s interpreter selection guide](https://code.visualstudio.com/docs/python/environments). This GUI procedure was not exercised during authoring. Treat the printed path as evidence, rather than trusting the editor label alone.

**Jupyter** presents a notebook: a document containing executable cells and saved outputs. Its **kernel** is the Python process executing those cells, and that process may differ from your terminal interpreter. Run `import sys; print(sys.executable)` in a cell before using a notebook, restart the kernel when you need a fresh state, and run cells from top to bottom. A later cell can otherwise depend on a variable left over from an earlier attempt. This primer starts no notebook server and installs no notebook packages; GUI and server setup are **(unverified)** here. Go deeper in Chapter 29 §29.7 for the project kernel and SSH connection.

## 3. Do it now: a thirty-minute working environment

The visible finish is a versioned CPU measurement, a passing test file, and a confirmed removal of only the disposable environment. Keep this section open in one laptop terminal. A **working directory** is the directory relative paths are interpreted from. Use the repository root throughout. The commands are already measured in the catalogue; the sequence here tells you when and why to run them.

**First five minutes: establish identity.** Change to the laptop repository path given above. Run entries 1, 3 and 4. Read all three answers. You should be able to point to the project interpreter independently of the system `python3`. The project can deliberately use a different release. A newer release is not automatically compatible with every package; compatibility is a property you check with installation and tests.

Check the Spark without altering it. **SSH**, Secure Shell, runs a command on another machine over an authenticated encrypted connection. The read-only command below changes to its repo and prints its hostname, processor architecture, Python version and executable. An **architecture** is the processor instruction family: native extensions compiled for one family cannot simply be copied to another.

**[run on the Spark]**

```bash
ssh -F /dev/null -o BatchMode=yes learner@192.0.2.11 'cd ~/file.transformer && hostname && .venv/bin/python -c "import sys, platform; print(platform.machine()); print(sys.version.split()[0]); print(sys.executable)"'
```

**[run on the Spark; observed output]**

```text
example-gpu-host
aarch64
3.12.3
/home/learner/file.transformer/.venv/bin/python
```

The command is typed on the laptop, but the four output lines come from the Spark. In this session the plain `ssh -o BatchMode=yes ...` failed with `Bad owner or permissions on /etc/ssh/ssh_config.d/20-systemd-ssh-proxy.conf`. The added `-F /dev/null` selects an empty SSH configuration file. It avoids that configuration error while leaving ordinary host-key checking enabled. Use the ordinary connection if it works on your terminal; use this measured workaround for the same failure. No system file was edited. If a host key is unknown or changed, stop and establish the machine's identity before accepting it.

The two interpreter paths belong to different machines. Keep the laptop as the Git source of truth and preserve the Spark's existing shared environment. Today's scratch venv is created only on the laptop. Copy source files when the workflow calls for it; recreate packages for the target machine rather than copying a venv containing x86 binaries to the Arm Spark.

**Next five minutes: make the scratch venv.** Run entry 5 once, then entry 6. If you already tried those entries, inspect the directory and continue from the install step. Do not run creation again over existing files. Observe that activation changes `command -v python` and that deactivation returns the shell to its previous state. Then run entry 7 with its explicit target. uv's [environment guide](https://docs.astral.sh/uv/pip/environments/) documents creation, activation and this explicit interpreter selection.

NumPy supplies arrays, which are rectangular collections of numbers. A **matrix** is a two-dimensional array; its **shape** gives the row and column counts. The script's default calculation multiplies two 100×100 matrices. The `@` operator performs matrix multiplication: each result cell combines one row of the left matrix with one column of the right matrix. You will learn the arithmetic in Chapter 2 and array programming in Chapter 4 §4.4. Today you only need to recognize which executable performs the operation and where the result appears.

**Next ten minutes: run and inspect.** Run entry 8. Read `python=`, `numpy=`, `executable=` and `OMP_NUM_THREADS=` before the timing row. The script lives in `code/day0`, outside the disposable environment, so deleting the environment does not delete your program. Its last column is a value from the result matrix, a quick correctness witness rather than a training accuracy.

Open [`first_python.py`](../code/day0/first_python.py). Find the seed `0`, the warm-up multiplication and the timed loop. A **seed** fixes the starting state of a random-number generator so repeated runs produce the same generated inputs. A **warm-up** runs the operation before measuring it so first-use setup is less likely to dominate. `perf_counter` is a clock intended for measuring elapsed durations. The **median** is the middle of the sorted timing samples; it reduces the influence of a single unusually slow sample. These are practical measurement choices, not a guarantee of identical timings.

Run the single test file through the scratch interpreter:

**[run here]**

```bash
OMP_NUM_THREADS=4 work/day0/venv-demo/bin/python -m pytest -q code/day0/test_day0.py
```

**[run here; observed output, 2026-10-06 — the count grows as primers add tests]**

```text
.........................................................ss............. [ 86%]
.....ss....                                                              [100%]
79 passed, 4 skipped in 0.86s
```

The script’s four tests (`test_first_python_*`) check a small multiplication against a scalar calculation, reject invalid measurement sizes, check multiple-size output, and reject zero repetitions. Other Day 0 authors add their own CPU checks to this shared file, so the test count grows; your number will differ from this transcript once more primers add tests. The four `s` marks are **skips**: those checks need pandas, which the scratch environment does not have (the project `.venv` has it, so the same file reports no skips there). A skip is reported, not hidden; `-rs` prints each reason. A **test** is a program that checks a stated behavior. `-q` asks pytest for concise output. Passing this file establishes these small contracts, not every later training program. To use the shorter spelling `pytest -q`, activate the intended environment first; the recorded project example is:

**[run here]**

```bash
source .venv/bin/activate
OMP_NUM_THREADS=4 pytest -q code/day0/test_day0.py
deactivate
```

**[run here; observed output, 2026-10-06 — the count grows as primers add tests]**

```text
........................................................................ [ 86%]
...........                                                              [100%]
83 passed in 1.55s
```

**Last ten minutes: preserve evidence and remove the scratch venv.** Run the experiment in the next section now, before cleanup: it needs this venv's interpreter. Its commands save their output under `work/day0/python_uv/` with `tee`, which prints and saves at once. **Redirection** is the plain alternative: adding `> some_file.txt` after a command sends its printed output to that file and *replaces* the file, so choose a new name when preserving a prior run. Read the saved files before deleting anything. The experiment turns this half hour's question (does the environment work?) into a research one (does the measured cost of matmul follow the `n³` arithmetic?), and its answer is a number you can be wrong about.

Then run the guarded cleanup below. It checks that the exact scratch directory exists and is not a symbolic link, a filesystem reference to another path. It removes that directory tree and prints whether it is gone. Never change the argument to `.venv`; that is the working project environment. There is no need to uninstall NumPy separately because all scratch packages live inside the removed environment.

**[run here]**

```bash
.venv/bin/python -c 'from pathlib import Path; import shutil; p=Path("work/day0/venv-demo"); assert p.is_dir() and not p.is_symlink(); shutil.rmtree(p); print("venv-demo removed:", not p.exists())'
```

**[run here; observed output]**

```text
venv-demo removed: True
```

Finish by repeating entry 3. You should still have the original project interpreter. This is what “disposable environment” means operationally: you kept the source and evidence, removed an isolated package installation, and left yourself able to continue the tutorial.

## 4. Practise the research loop

### 🔬 Do: time matrix multiplication at three sizes

**Question.** Multiplying two `n × n` matrices takes about `2n³` arithmetic operations, so doubling `n` multiplies the work by 8. Does the measured time on this laptop grow that fast?

**Research move: compare a measured scaling exponent with theory, within a stated tolerance.** If time grows like `n^k`, then doubling `n` multiplies time by `2^k`, so `k = log2(time at 600 / time at 300)`. Theory says `k = 3` for the arithmetic. You measure `k`, repeat the measurement, and decide in advance how close counts as agreement.

**Hypothesis and prediction (write both in your log before running).** Predict the direction (larger matrices take longer) and predict yes/no with a threshold: "the measured `k` from 300 to 600 is within 0.3 of 3 in all three runs." Also predict whether `k` from 100 to 300 is larger or smaller than `k` from 300 to 600.

**Design.** Change only the size: 100, 300 and 600. Held fixed: machine, interpreter, NumPy release, seed, thread request (`OMP_NUM_THREADS=4`) and repetition count (7). The baseline is the smallest matrix. Input generation and warm-up are outside the timed region. You are not measuring program startup, package download, or a GPU. The first result cell is a correctness witness: it must be identical for the same seed in every run.

**Metric.** Median milliseconds per size, and the two exponents `k(100→300)` and `k(300→600)`.

**Variance source (the error bar).** The range of each exponent across three runs. Elapsed time is sensitive to competing work; the first result cell should not vary at all.

**Commands [run here]** (a few seconds):

```bash
mkdir -p work/day0/python_uv
for i in 1 2 3; do
  OMP_NUM_THREADS=4 work/day0/venv-demo/bin/python code/day0/first_python.py --sizes 100 300 600 --repeats 7 \
    | tee work/day0/python_uv/matmul_run$i.txt
done
for f in work/day0/python_uv/matmul_run*.txt; do
  awk '$1==100{a=$2} $1==300{b=$2} $1==600{c=$2} END{printf "%s k(100->300)=%.2f k(300->600)=%.2f\n", FILENAME, log(b/a)/log(3), log(c/b)/log(2)}' "$f"
done | tee work/day0/python_uv/exponents.txt
```

| Run | 100 median ms | 300 | 600 | First cells identical? | k(100→300) | k(300→600) |
|---|---|---|---|---|---|---|
| 1 | | | | | | |
| 2 | | | | | | |
| 3 | | | | | | |

<details><summary>Author's reference outputs (open after you have written your predictions and run yours)</summary>

The single run first recorded for this primer **[run here; observed output]**:

```text
python=3.13.5 numpy=2.5.3
executable=/home/learner/Research/file.transformer/work/day0/venv-demo/bin/python
OMP_NUM_THREADS=4
size median_ms first_cell
100 0.016790 13.381691
300 0.151198 -10.478081
600 1.044491 -25.593483
```

From those numbers, `k(100→300) = 2.00` and `k(300→600) = 2.79`. The three-run loop on the same laptop, 2026-10-06 **[run here]**, using the project's `.venv` interpreter (the same Python 3.13.5 and NumPy 2.5.3) because the demo venv is created during this primer. The three size rows of each run are condensed onto one line here; the exponent lines are exact:

```text
100 0.015840 13.381691    300 0.200798 -10.478081    600 1.347356 -25.593483
100 0.021820 13.381691    300 0.215448 -10.478081    600 1.254966 -25.593483
100 0.014850 13.381691    300 0.186758 -10.478081    600 1.151587 -25.593483
work/day0/python_uv/matmul_run1.txt k(100->300)=2.31 k(300->600)=2.75
work/day0/python_uv/matmul_run2.txt k(100->300)=2.08 k(300->600)=2.54
work/day0/python_uv/matmul_run3.txt k(100->300)=2.30 k(300->600)=2.62
```

The first cells are identical in every run, as they must be. `k(300→600)` ranged 2.54–2.79 over four runs: below 3 every time, and outside the 0.3 tolerance in two of four. `k(100→300)` was lower still (2.00–2.31). Time grew more slowly than the arithmetic, most at small sizes.

</details>

**Analysis questions.** Is your `k` below 3, and by more than its range? Why would a small matrix take *more* time per operation than the arithmetic count predicts (fixed call overhead, a less efficient kernel choice, threads that cost more to start than they save)? Which part of the output should stay stable with the same seeded inputs, and did it?

**What would change your mind.** A `k(300→600)` within 0.3 of 3 in every run would mean time already tracks the arithmetic at these sizes. A `k` above 3.3 would mean something besides arithmetic grows faster than `n³` (for example, a matrix falling out of cache). A first result cell that differs between runs means the inputs or the code changed, and the timings are not comparable.

**What this does not show.** A universal scaling law: three sizes and one machine cannot establish one. Do not claim `OMP_NUM_THREADS=4` proved four workers actually executed; if you change a backend's thread setting, treat that as a new experiment and record it. **Cache** means a faster storage layer holding recently used data; whether it explains the low exponent is a hypothesis, not a result of this experiment.

### 📓 Act: the researcher's log

**[expected; reader writes this]** Append an entry to `work/day0/log.md`, creating its parent directory if necessary, in the [research log format](../code/research/research_log_template.md). This is the practice version of the feedback loop in [`MENTOR.md`](../MENTOR.md).

```text
### Day 0: Python and uv, matmul scaling exponent
Date (with timezone), machine, interpreter:
Question: does matmul time on this laptop grow like n^3 between n=300 and n=600?
Prediction (written before running): k within 0.3 of 3 in 3/3 runs: yes / no ; k(100->300) larger / smaller than k(300->600)
Result: k(300->600) ____ , ____ , ____ ; k(100->300) ____ , ____ , ____ ; first cells identical: ____ ; raw: work/day0/python_uv/
Surprise:
Prediction score (hit = both parts right; near = one right; miss = neither): ____
Next (one change, e.g. add n=1200 to see whether k approaches 3, everything else fixed):
Critique and my response:
```

**Score the prediction** against what you wrote before running.

**Open questions** (one line each):

1. At what size does `k` reach 3, if ever, on this laptop? [Chapter 32](32_profiling_and_optimization.md) explains why small kernels are dominated by overhead.
2. How does the same question look for a GPU, where launch overhead is larger? The [GPU quickstart](00_primer_gpu_quickstart.md) and [Chapter 28 §28.8](28_dgx_spark_and_nvidia_platform.md) measure it.
3. Training cost is often quoted as `6 × parameters × tokens`; what does that formula assume about exponents like this one? [Chapter 36](36_experiments_one_gpu_to_many.md) measures real throughput against such estimates.

**Submit for critique.** Render the prompt, replace its `TASK:` line with the Day 0 variant from [critique_prompt.md](../code/research/critique_prompt.md), and ask for a review against [rubric.md](../code/research/rubric.md) dimensions 1 and 5; ask it to critique the claim and the controls:

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY="$(sed -n '/^### Day 0: Python and uv/,$p' work/day0/log.md)" ABSTRACT=none RESULTS=none \
  RAW=work/day0/python_uv/exponents.txt > work/day0/python_uv_critique_prompt.txt
```

Record the critique and a three-line response (agree / disagree with evidence / next step) in the entry.

**Done when** this prints `ok` (it fails on a fresh clone):

```bash
test "$(grep -sc 'k(300->600)' work/day0/python_uv/exponents.txt)" -ge 3 2>/dev/null \
  && test -s work/day0/python_uv_critique_prompt.txt \
  && sed -n '/^### Day 0: Python and uv/,/^### /p' work/day0/log.md | grep -Eq '^Prediction score[^:]*: *(hit|near|miss)' && echo ok
```

## 5. When it breaks

Read the final exception line, then the file and line immediately above it. A **traceback** lists the calls leading to a failure. Do not delete the evidence before understanding whether the failure concerns shell lookup, imports or your program.

| Symptom | Likely cause | First check and repair |
|---|---|---|
| `python3: command not found` | No interpreter under that name on PATH | Check the explicit `.venv/bin/python`; consult Chapter 28b §28b.6 for user-space setup. |
| `No module named numpy` | Wrong interpreter or missing package | Print `sys.executable`; install into the intended scratch interpreter explicitly. |
| `No module named pip` | Venv created without pip | Use `uv pip list --python ...`; for this scratch exercise create with `--seed`. |
| `No module named pytest` | Test runner absent from selected environment | Install pytest into that target, then use its `python -m pytest`. |
| `can't open file` | Wrong working directory or filename | Return to the laptop repo root and inspect `code/day0/first_python.py`. |
| Import seems to load your own file | Module name collision | Print `numpy.__file__`; rename the local `numpy.py` and inspect imports again. |
| uv cannot download packages | Network or index failure | Keep the exact install error; check connectivity; do not reinstall system Python. |
| Spark SSH reports config permissions | Workstation rejects a system SSH config file | Try the measured `-F /dev/null` connection; retain host-key verification. |

A successful command normally has exit status zero; a failed command normally returns a nonzero status. The shell exposes the last status as `$?`. A Python exception is a failed calculation, not proof that the interpreter installation is corrupt. Fix the smallest demonstrated problem first.

## 6. Go deeper

| Need | Read next | Why stop at the primer today? |
|---|---|---|
| Python values, loops, functions and classes | [Chapter 4 §4.3](04_coding_from_zero.md#43-just-enough-python) | Environment operation comes before writing a model. |
| NumPy shapes and multiplication | [Chapter 4 §4.4](04_coding_from_zero.md#44-numpy-arrays-and-shapes) | This primer only verifies one script's inputs and output. |
| Complete environment choices | [Chapter 28b §28b.6](28b_spark_workstation_setup.md) (portable overview) | Resolver, indexes and compatible compiled packages need more context. |
| Spark packages and installation | [Chapter 29 §§29.3–29.6](29_nvidia_dev_environment.md#293-python-on-the-spark-four-options-one-recommendation) | Keep the existing Spark environment until its setup chapter. |
| Notebook and editor connection | [Chapter 29 §29.7](29_nvidia_dev_environment.md#297-jupyter-and-the-ide-attached-to-the-venv) | Selecting a kernel is a separate operation from activating Bash. |
| Import and environment failures | [Chapter 29 §§29.8–29.9](29_nvidia_dev_environment.md#298-project-hygiene-for-ml-experiments) | Diagnose the exact failure before broad repairs. |

## 7. ✅ Check yourself

1. **What decides where `import numpy` looks?** The running interpreter and its `sys.path`. Activation influences which interpreter the shell launches; it does not rewrite every interpreter on the machine.
2. **Must you activate before `.venv/bin/python script.py`?** No. The explicit executable path selects the venv directly.
3. **Why use `python -m pytest` instead of an unexplained `pytest`?** It makes the interpreter choice explicit. After correct activation, `pytest -q` is also convenient.
4. **Can you copy the laptop venv to the Spark?** Recreate it for the target architecture instead. Copy source and requirement declarations; preserve the Spark's existing shared venv today.
5. **What does a passing test file plus a timing row establish?** The tested contracts passed and the specified CPU operation took the recorded time under the recorded conditions. It does not establish whole-repository correctness or GPU performance.

## Sources

Accessed 2026-12-08. `uv --help`, `uv venv --help` and `uv pip install --help` on the laptop (uv 0.12.23) are the fastest check for uv flags.

**Primary sources**

1. *venv — Creation of virtual environments*, Python documentation, <https://docs.python.org/3/library/venv.html> (section 1: `sys.prefix != sys.base_prefix`, activation and PATH, no need to activate, recreate instead of copying; Check yourself 2 and 4).
2. *Command line and environment*, Python documentation, <https://docs.python.org/3/using/cmdline.html> (entries 2, 9, 10 and 13: `-c`, `-m`, `-i`, the first `sys.path` entry).
3. *sys — System-specific parameters and functions*, Python documentation, <https://docs.python.org/3/library/sys.html> (section 1 and entries 3 and 13: `sys.executable`, `sys.prefix`, `sys.base_prefix`, `sys.path`).
4. *Using Python environments*, uv documentation (Astral), <https://docs.astral.sh/uv/pip/environments/> (entries 5–7, 15 and 17: `uv venv`, activation, `--python`, `--system`).
5. *Requirements File Format*, pip documentation (PyPA), <https://pip.pypa.io/en/stable/reference/requirements-file-format/> (entries 16 and 17).
6. *OpenMP API Specification 5.0*, section 6.2 `OMP_NUM_THREADS`, OpenMP Architecture Review Board, <https://www.openmp.org/spec-html/5.0/openmpse50.html> (entry 18).
7. *Python environments in VS Code*, Microsoft, <https://code.visualstudio.com/docs/python/environments> (“Choosing Python in your editor”).

**Secondary sources to expand with**

- *Python Packaging User Guide* (PyPA, packaging.python.org): distributions, wheels, indexes and virtual environments in full.
- The uv documentation's “Projects” and “Resolution” guides: lock files and the resolver that Chapter 28b §28b.6 uses.
- Brett Cannon, “Why you should use `python -m pip`” (blog post): the reasoning behind Check yourself 3.

**Unverified claims**

- “Multiplying two `n × n` matrices takes about `2n³` arithmetic operations” (section 4) is the textbook count (`n³` multiplications and about `n³` additions); no source page was opened for it in this pass (unverified).
- Whether NumPy's matrix-multiply backend on this laptop obeys `OMP_NUM_THREADS` (entry 18, section 4) was not measured (unverified); the lesson already says not to claim it.

Next: [Day 0 primer: Git →](00_primer_git.md) (required chain: Linux/bash → Python/uv → **Git** → GPU → Chapter 0).
