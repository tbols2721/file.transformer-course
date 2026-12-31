# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Notebook 0p-python: interpreters, virtual environments and uv, looked at from inside Python
#
# Companion to [Day 0 primer: Python, uv and virtual environments](../tutorial/00_primer_python_uv.md).
# The lesson teaches the commands. This notebook opens the box: it asks the running Python **which interpreter it
# is**, **where it looks for packages**, and **what makes a folder a virtual environment**, then builds a throwaway
# environment in a temporary folder and compares it with the project's. Nothing is downloaded and nothing is
# installed: the throwaway environment is created empty, with the standard library's `venv` module, and deleted at
# the end. Where the lesson's step needs the network (installing NumPy and pytest), the notebook prints the lesson's
# recorded transcript (from [`runs/day0/transcripts_p0b.json`](../runs/day0/transcripts_p0b.json)) and reproduces
# its package count offline from the metadata already on disk.
#
# **What you can tinker with** (look for `# <- edit me`)
# - the module whose location you look up, and the name of the file that shadows it
# - the directory you put in front of `PATH`
# - the packages whose dependency closure you compute
# - the sample `pyproject.toml` text that is parsed as data
# - the matrix sizes and repeat count of the lesson's timing experiment (run through the lesson's own
#   `code/day0/first_python.py`)
#
# **Run time:** a few seconds.
#
# **How to read this notebook.** Before each code cell a text cell says what the cell does, gives a *Say it aloud*
# line and a *Predict first* prompt. Write your prediction down, then run the cell. After it, *What to notice*
# points at the result.

# %% [markdown]
# ## 0. Setup: a scratch folder and a helper that reads each command aloud
#
# `run(args, says)` prints the command as you would type it (`$ ...`), prints `# says` (how to read it aloud), runs
# it as a child process, and prints its output and **exit code** (0 means success). To keep the printed commands
# short, the scratch folder is shown as `$SCRATCH` and this notebook's interpreter as `$PY`. `recorded(key)` prints
# what the lesson's author recorded for the corresponding command. When a child Python fails, its error report (a
# **traceback**) is shown with its first line replaced by a short explanation; the last line names the error.
#
# **Say it aloud:** "`subprocess.run([program, argument, ...])` starts a separate process; this notebook's Python
# keeps running and waits for it."

# %%
import importlib.util
import json
import math
import os
import shutil
import site
import statistics
import subprocess
import sys
import tempfile
import time
import tomllib
import venv
from importlib import metadata
from pathlib import Path

import matplotlib.pyplot as plt
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

sys.path.insert(0, ".")
from nbhelpers import CODE

# %matplotlib inline
ROOT = CODE.parent
LESSON = (ROOT / "tutorial" / "00_primer_python_uv.md").read_text()
RECORDED = json.loads((ROOT / "runs" / "day0" / "transcripts_p0b.json").read_text())
SCRATCH = Path(tempfile.mkdtemp(prefix="nb00p_python_")).resolve()
PY = sys.executable


def short(text):
    return str(text).replace(str(SCRATCH), "$SCRATCH").replace(PY, "$PY")


class Result(subprocess.CompletedProcess):
    """The finished command (.stdout, .stderr, .returncode). The empty method only stops Jupyter from echoing the
    whole object under a cell whose last line is a run(...) call; the helper has printed it already."""

    def _ipython_display_(self):
        pass


def run(args, says="", cwd=None, env=None, show=True):
    args = [str(a) for a in args]
    env = dict(os.environ if env is None else env, NO_COLOR="1", PYTHON_COLORS="0")   # plain text, no colour codes
    env.pop("FORCE_COLOR", None)
    r = subprocess.run(args, cwd=cwd or SCRATCH, env=env, capture_output=True, text=True, timeout=120)
    if show:
        print("$", " ".join(repr(short(a)) if (" " in a or ";" in a) else short(a) for a in args))
        if says:
            print("#", says)
        for line in r.stdout.rstrip("\n").splitlines():
            print("  " + short(line))
        for line in r.stderr.rstrip("\n").splitlines():
            if line.startswith("Traceback"):            # Python's error report: read it from the bottom up
                line = "(Python traceback: the lines below lead to the error named on the last line)"
            print("  [stderr] " + short(line))
        print(f"  [exit code {r.returncode}]\n")
    return Result(r.args, r.returncode, r.stdout, r.stderr)


def recorded(key):
    entry = RECORDED[key]
    print(f"--- the lesson recorded (key {key!r}, exit {entry['exit']}):")
    for line in entry["command"].strip().splitlines():
        print("  $ " + line)
    for line in entry["output"].rstrip("\n").splitlines():
        print("  | " + line)
    print()


print("scratch folder ($SCRATCH):", SCRATCH)
print("inside the repository?   :", ROOT in SCRATCH.parents)

# %% [markdown]
# **What to notice.** The scratch folder is under the system's temporary directory, outside the repository. The
# lesson builds its demonstration environment under `work/day0/`; this notebook must not write there, so it uses
# the temporary folder instead.

# %% [markdown]
# ## 1. Which Python is running this cell?
#
# Three values from the standard-library module `sys` answer the lesson's first question, "which executable?":
#
# - `sys.executable`: the file that was started to run this code;
# - `sys.prefix`: the folder of the **environment** this interpreter belongs to;
# - `sys.base_prefix`: the folder of the underlying Python **installation**.
#
# In a virtual environment the last two differ; in a plain installation they are equal. That comparison is the
# lesson's one-command proof.
#
# **Say it aloud:** "If `sys.prefix` is not `sys.base_prefix`, this Python is running inside a virtual environment."
#
# **Predict first:** is this notebook's kernel running inside a virtual environment? Which folder?

# %%
print("sys.executable  :", sys.executable)
print("sys.prefix      :", sys.prefix)
print("sys.base_prefix :", sys.base_prefix)
print("in a virtual environment (prefix != base_prefix):", sys.prefix != sys.base_prefix)
print("version         :", sys.version.split()[0])
print("the environment is the repository's .venv:", Path(sys.prefix) == ROOT / ".venv")
print()
recorded("py_identity")

# %% [markdown]
# **What to notice.** The kernel is the project's `.venv` interpreter, and the proof prints `True`, as in the
# lesson's recording. `sys.base_prefix` points at the system installation the environment was made from. The
# environment is not a second copy of Python; the next cell shows what it really contains.

# %% [markdown]
# ## 2. What makes a folder a virtual environment: `pyvenv.cfg` and a link
#
# A virtual environment is a folder with three things: a small text file `pyvenv.cfg`, a `bin/python` entry that is
# a **symbolic link** (a pointer) to the real interpreter, and its own `site-packages` folder for installed
# packages. When the linked Python starts, it sees `pyvenv.cfg` next to its launch path and sets `sys.prefix` to
# that folder. We read the file as data: each line is `key = value`.
#
# **Say it aloud:** "`home` in pyvenv.cfg is the folder of the real Python this environment borrows."
#
# **Predict first:** is `.venv/bin/python` a full copy of the interpreter, or a link to one? Where does it lead?

# %%
def read_cfg(path):
    """Parse pyvenv.cfg: 'key = value' per line -> dict."""
    return dict((part.strip() for part in line.split("=", 1)) for line in Path(path).read_text().splitlines() if "=" in line)


cfg = read_cfg(Path(sys.prefix) / "pyvenv.cfg")
for key, value in cfg.items():
    print(f"  {key:30s} = {value}")
exe = Path(sys.executable)
print("\nbin/python is a symbolic link:", exe.is_symlink())
hop = exe
while hop.is_symlink():                                 # follow the chain of links one hop at a time
    target = hop.parent / os.readlink(hop)
    print(f"  {hop}  ->  {os.readlink(hop)}")
    hop = target
print("the real interpreter file     :", exe.resolve(), f"({exe.resolve().stat().st_size:,} bytes)")
print("its folder equals cfg['home'] :", str(exe.resolve().parent) == cfg["home"])
print("site-packages of this environment:", [p for p in site.getsitepackages() if Path(p).exists()])

# %% [markdown]
# **What to notice.** `bin/python` is a link; the interpreter itself lives in the folder named by `home`. So the
# environment costs almost nothing and depends on that system Python staying in place, which is why the lesson says
# environments are recreated, not copied or moved. `include-system-site-packages = false` is the isolation switch:
# packages installed for the system Python are not visible here.

# %% [markdown]
# ## 3. `sys.path`: the ordered list of places `import` searches
#
# `import numpy` does not search the whole disk. Python walks `sys.path`, a list of folders, **in order**, and takes
# the first match. `importlib.util.find_spec("numpy")` performs that search without importing and reports where the
# module would come from.
#
# **Say it aloud:** "`import x` means: look for `x` in each folder of `sys.path`, first to last, and stop at the
# first hit."
#
# **Predict first:** which `sys.path` entry will NumPy be found in: one of the standard-library folders or
# `site-packages`?

# %%
MODULE = "numpy"                                        # <- edit me: try "json", "torch", "nbhelpers"

for i, entry in enumerate(sys.path):
    kind = ("this environment's site-packages" if entry in site.getsitepackages()
            else "standard library (base installation)" if entry.startswith(sys.base_prefix + "/lib")
            else "added by Jupyter or by this notebook's setup")
    print(f"  sys.path[{i}] = {entry!r:70s} {kind}")
spec = importlib.util.find_spec(MODULE)
print(f"\n{MODULE} would be loaded from: {spec.origin}")
found_in = [i for i, entry in enumerate(sys.path) if entry and Path(spec.origin).is_relative_to(Path(entry).resolve())]
print(f"that is inside sys.path[{found_in[0]}]")
print(f"installed version, from the package's metadata: {metadata.version(MODULE) if MODULE != 'json' else 'n/a (standard library)'}")
print()
recorded("py_import")
recorded("py_path")

# %% [markdown]
# **What to notice.** The standard-library folders belong to the base installation (they start with
# `sys.base_prefix`), and the environment contributes exactly one folder, its `site-packages`. NumPy is found
# there. The entries in front were added by Jupyter and by this notebook's setup lines (that is how `nbhelpers`
# and the lesson's code become importable); the lesson's recorded `python -c` run shows `''` first instead, which
# means "the current directory". If the printed NumPy version is newer than the lesson's recording, the project
# environment has been updated since the lesson was written: a version belongs to an environment at a point in time.

# %% [markdown]
# ## 4. Order matters: a local file can hide an installed package
#
# The lesson's gotcha: "A local file named `numpy.py` can hide the installed package." For `python -c ...` the
# first search entry is the current directory, so a file there wins. We prove it in a child process whose current
# directory contains a decoy file, and then run the same command from a clean directory.
#
# **Say it aloud:** "The first match on `sys.path` wins, even if it is the wrong file."
#
# **Predict first:** what will `numpy.__file__` print when the current directory contains `numpy.py`?

# %%
DECOY = "numpy.py"                                      # <- edit me
decoy_dir = SCRATCH / "shadow"
decoy_dir.mkdir()
(decoy_dir / DECOY).write_text('print("  (the decoy file is running, not the real package)")\n')
probe = f"import {DECOY[:-3]} as m; print(m.__file__); print('has attribute array:', hasattr(m, 'array'))"
run([PY, "-c", probe], "import from a folder that contains the decoy", cwd=decoy_dir)
(SCRATCH / "clean").mkdir()
run([PY, "-c", probe], "the same command from a folder without it", cwd=SCRATCH / "clean")

# %% [markdown]
# **What to notice.** Same interpreter, same command, different current directory, different module. With the decoy
# present, `import` loaded the local file and the real package's `array` function is missing. Name your own scripts
# for their task (`first_python.py`), never after a package.

# %% [markdown]
# ## 5. Build a throwaway environment with the standard library
#
# `venv.EnvBuilder(with_pip=False, symlinks=True).create(folder)` is what `python -m venv --without-pip folder`
# runs. `with_pip=False` means no installer is put inside it, so nothing needs the network. The lesson's entry 5
# does the same job with `uv venv ... --seed` (which also adds pip); we print its recording.
#
# **Say it aloud:** "Creating an environment makes a folder, a config file, a link to Python and an empty
# site-packages. It installs nothing."
#
# **Predict first:** how many packages will the new environment's `site-packages` contain?

# %%
ENV = SCRATCH / "venv-demo"
t0 = time.perf_counter()
venv.EnvBuilder(with_pip=False, symlinks=True).create(ENV)
print(f"created $SCRATCH/venv-demo in {(time.perf_counter() - t0) * 1000:.0f} ms\n")
for path in sorted(ENV.rglob("*")):
    depth = len(path.relative_to(ENV).parts)
    if depth <= 2 or path.name == "site-packages":
        link = f"  ->  {os.readlink(path)}" if path.is_symlink() else ""
        print("  " + "    " * (depth - 1) + path.name + ("/" if path.is_dir() and not path.is_symlink() else "") + link)
print("\npyvenv.cfg of the new environment:")
for key, value in read_cfg(ENV / "pyvenv.cfg").items():
    print(f"  {key:30s} = {short(value)}")
new_site = next(ENV.glob("lib/python*/site-packages"))
print("\nentries in its site-packages:", sorted(p.name for p in new_site.iterdir()))
print("total size of the environment:", sum(p.lstat().st_size for p in ENV.rglob("*")), "bytes")
print()
recorded("venv_create")

# %% [markdown]
# **What to notice.** The whole environment is a few small files: the config, the activation scripts and links to
# the interpreter. Its `home` is the same system folder as the project environment's `home` (an environment made
# *from* an environment still points at the real installation). Its `site-packages` is empty.

# %% [markdown]
# ## 6. Ask the new environment's Python the same questions
#
# We start the new environment's interpreter by its full path (no activation needed) and ask for the values from
# sections 1 and 3. Then we try two imports in it: `json` from the standard library, and `numpy`.
#
# **Say it aloud:** "The interpreter I launch decides which packages I can import."
#
# **Predict first:** will `import json` work in the empty environment? Will `import numpy`?

# %%
ENV_PY = ENV / "bin" / "python"
run([ENV_PY, "-c", "import sys; print(sys.executable); print(sys.prefix); print(sys.base_prefix); "
                   "print(sys.prefix != sys.base_prefix); print(sys.path[-1])"],
    "which interpreter, which environment, in a venv?, last search folder")
run([ENV_PY, "-c", "import json; print('json loaded from', json.__file__)"], "a standard-library module")
r = run([ENV_PY, "-c", "import numpy"], "a package installed in the project's .venv, not here")
print("this notebook's Python can import numpy:", importlib.util.find_spec("numpy") is not None,
      "| the new environment's Python can:", r.returncode == 0)

# %% [markdown]
# **What to notice.** The new interpreter reports its own folder as `sys.prefix`, the same `sys.base_prefix` as
# before, and `True`. `json` loads because the standard library comes with the base installation. `numpy` fails
# with `ModuleNotFoundError` and exit code 1: NumPy is installed, on this very machine, but in a different
# environment. "The right package in the wrong Python" looks exactly like this error.

# %% [markdown]
# ## 7. Activation is an edit of `PATH`, nothing more
#
# **PATH** is the shell's ordered list of folders to search for a program name. `source venv-demo/bin/activate`
# puts the environment's `bin` folder at the front of PATH (and sets `VIRTUAL_ENV`), so the bare word `python` now
# finds that environment's interpreter. `deactivate` restores the old PATH. We watch it happen in one child Bash,
# then do the same lookup in Python with `shutil.which`.
#
# **Say it aloud:** "Activation changes which file the word `python` finds, in this one shell only."
#
# **Predict first:** after the child Bash exits, has this notebook's own PATH changed?

# %%
path_before = os.environ["PATH"]
script = ('echo "before  : $(command -v python3)"; source venv-demo/bin/activate; '
          'echo "activated: $(command -v python3)"; echo "VIRTUAL_ENV=$VIRTUAL_ENV"; '
          'echo "PATH starts with: ${PATH%%:*}"; python -c "import sys; print(sys.prefix != sys.base_prefix)"; '
          'deactivate; echo "after   : $(command -v python3)"')
run(["bash", "-c", script], "look up python3, activate, look again, deactivate, look again")

FRONT = ENV / "bin"                                     # <- edit me: any folder to put first on PATH
print("shutil.which('python3') with the current PATH   :", short(shutil.which("python3")))
print("shutil.which('python3') with FRONT put in front :", short(shutil.which("python3", path=f"{FRONT}{os.pathsep}{path_before}")))
print("this notebook's PATH is unchanged:", os.environ["PATH"] == path_before)
print()
recorded("py_activate")

# %% [markdown]
# **What to notice.** The same name, `python3`, resolved to two different files before and after activation; the
# only thing that changed was the front of PATH. The child Bash's change died with it: this notebook's PATH is the
# same as before, which is the lesson's misconception corrected ("activation edits the current shell's search
# path; each invocation starts its own process"). Writing the interpreter's full path, as section 6 did, skips the
# lookup entirely.

# %% [markdown]
# ## 8. Installed packages are folders with metadata you can read
#
# Installing a package copies its code into `site-packages` and adds a `NAME-VERSION.dist-info` folder holding its
# metadata: name, version, what it requires, and a `RECORD` listing every installed file with a hash. The
# standard-library module `importlib.metadata` reads those folders. `pip list` and `uv pip list` print the same
# information.
#
# **Say it aloud:** "A package's version is not a property of Python; it is written in a folder inside one
# environment's site-packages."
#
# **Predict first:** how many distributions does the empty environment have?

# %%
here = sorted(metadata.distributions(), key=lambda d: d.metadata["Name"].lower())
print("distributions installed in this notebook's environment:", len(here))
dist = metadata.distribution("numpy")
print("\nnumpy version         :", dist.version)
print("metadata folder       :", Path(dist._path).name)
print("files it installed    :", len(dist.files))
first = next(f for f in dist.files if f.hash)
print("one RECORD line       :", first, "| hash", first.hash.mode, first.hash.value[:16] + "...", "| size", first.size)
print("numpy requires        :", dist.requires or "nothing")
print("pytest requires       :")
for line in metadata.requires("pytest"):
    print("   ", line)
r = run([ENV_PY, "-c", "from importlib import metadata; print(len(list(metadata.distributions())))"],
        "count the distributions in the empty environment")

# %% [markdown]
# **What to notice.** This environment holds many distributions; the fresh one holds none. Each `requires` line is
# a **requirement**: a name, an optional version range, and sometimes a condition after `;` (a **marker**), for
# example "only on Windows" or "only for old Python versions". An installer's first job, **resolving**, is to
# follow these lines until it has a complete, consistent set.

# %% [markdown]
# ## 9. Resolve by hand: why "install numpy pytest" installs more than two packages
#
# The lesson's entry 7 runs `uv pip install ... numpy pytest` and uv answers "Resolved 6 packages". That step needs
# the network, so we do not run it. But the dependency information is already on disk, so we can walk it ourselves:
# start from the requested names, read each package's requirements, keep the ones whose marker is true on this
# machine, and repeat until nothing new appears. The result is the **dependency closure**.
#
# **Say it aloud:** "Resolving means: follow 'requires' links until the set stops growing."
#
# **Predict first:** NumPy requires nothing. How many packages must pytest bring with it to make six in total?

# %%
WANTED = ["numpy", "pytest"]                            # <- edit me: try ["matplotlib"] or ["torch"]


def closure(names, verbose=True):
    """Follow importlib.metadata 'requires' lines (markers evaluated for this machine) until nothing new appears."""
    resolved, queue = {}, [(name, "requested") for name in names]
    while queue:
        name, why = queue.pop(0)
        key = canonicalize_name(name)
        if key in resolved:
            continue
        try:
            d = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            resolved[key] = None
            continue
        resolved[key] = d.version
        if verbose:
            print(f"  + {key}=={d.version:10s} ({why})")
        for line in d.requires or []:
            req = Requirement(line)
            if req.marker is None or req.marker.evaluate({"extra": ""}):
                queue.append((req.name, f"required by {key}: {line}"))
            elif verbose and "extra" not in str(req.marker):
                print(f"      skipped {req.name}: marker `{req.marker}` is false here")
    return resolved


resolved = closure(WANTED)
print("\npackages in the closure:", len(resolved))
print()
recorded("py_install")
lesson_names = sorted(l.split("+ ")[1].split("==")[0] for l in RECORDED["py_install"]["output"].splitlines() if l.startswith(" + "))
print("the lesson's installed names:", lesson_names)
print("same set of names as our closure:", lesson_names == sorted(resolved))

# %% [markdown]
# **What to notice.** Walking the metadata offline gives the same package names the lesson's real install printed.
# The skipped lines show markers at work: some requirements apply only on another operating system or an older
# Python. The versions can differ from the lesson's recording, because "numpy" without a version means "whatever
# is newest that fits" on the day of the install. Pinning that down is what the next section is about.

# %% [markdown]
# ## 10. Requirement files, `pyproject.toml` and lock files, read as data
#
# Three kinds of file describe an environment:
#
# - **`requirements.txt`**: one requirement per line, usually with ranges (`numpy>=1.24`). This repository has one;
#   we parse it and check each line against what is installed.
# - **`pyproject.toml`**: a project's own description in TOML, including a `dependencies` list. This repository
#   does not use one (the cell checks), so we parse a small sample with the standard library's `tomllib`.
# - a **lock file** (`uv.lock`, or the output of `pip freeze`): every package of the closure with its **exact**
#   version, so the environment can be rebuilt identically. We print the lock-style lines for section 9's closure.
#
# **Say it aloud:** "A requirement says what is acceptable; a lock says exactly what was chosen."
#
# **Predict first:** is `numpy>=1.24` satisfied by the installed NumPy? Would `numpy<2` be?

# %%
print("files present at the repository root:",
      {name: (ROOT / name).exists() for name in ("requirements.txt", "pyproject.toml", "uv.lock")}, "\n")

lines = [l.split("#", 1)[0].strip() for l in (ROOT / "requirements.txt").read_text().splitlines()]
reqs = [Requirement(l) for l in lines if l]
print(f"requirements.txt: {len(reqs)} requirements. The first eight, checked against this environment:")
print(f"  {'name':14s} {'allowed':10s} {'installed':12s} satisfied")
for req in reqs[:8]:
    installed = metadata.version(req.name)
    print(f"  {req.name:14s} {str(req.specifier) or 'any':10s} {installed:12s} {req.specifier.contains(installed, prereleases=True)}")
unsatisfied = [r.name for r in reqs if not r.specifier.contains(metadata.version(r.name), prereleases=True)]
print("requirements not satisfied by this environment:", unsatisfied or "none")
print("would `numpy<2` be satisfied?", Requirement("numpy<2").specifier.contains(metadata.version("numpy")))

SAMPLE_PYPROJECT = '''
[project]
name = "day0-demo"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = ["numpy>=1.24", "pytest>=7"]      # <- edit me
'''
(SCRATCH / "pyproject.toml").write_text(SAMPLE_PYPROJECT)
with open(SCRATCH / "pyproject.toml", "rb") as f:
    project = tomllib.load(f)["project"]
print("\nsample pyproject.toml parsed by tomllib:", project)
print("its dependencies as (name, range):", [(Requirement(d).name, str(Requirement(d).specifier)) for d in project["dependencies"]])

print("\nlock-style lines for the closure of", WANTED, "(what `pip freeze` would print for these):")
for name, version in sorted(resolved.items()):
    print(f"  {name}=={version}")

# %% [markdown]
# **What to notice.** A requirement line is structured data: a name and a set of allowed versions that you can test
# an installed version against. Every line of the repository's `requirements.txt` is satisfied by this
# environment. The lock-style lines replace each range by one exact version; a real lock file (`uv.lock`) records
# the same thing plus a hash of each downloaded file, like the hash in section 8's `RECORD` line.

# %% [markdown]
# ## 11. uv: the same jobs, one fast tool
#
# `uv` is a separate program (not a Python package you import) that creates environments and installs packages. The
# lesson uses `uv venv` and `uv pip install --python ...`. Here we run only commands that need no network, with
# `UV_OFFLINE=1` set and uv's cache pointed at the scratch folder so nothing of yours is touched: `uv --version`,
# `uv venv` (without `--seed`, so nothing is downloaded) and `uv pip list`. If uv is not installed, the cell prints
# the lesson's recorded transcripts instead and says so.
#
# **Say it aloud:** "`--python PATH` tells uv which environment to act on; I never have to guess."
#
# **Predict first:** how will the environment made by `uv venv` differ from the one made by the `venv` module?

# %%
UV = shutil.which("uv")
uv_env = dict(os.environ, UV_OFFLINE="1", UV_NO_PROGRESS="1", UV_CACHE_DIR=str(SCRATCH / "uv-cache"))
uv_ok = False
if UV:
    print("path taken: LIVE (uv found at", UV + ")\n")
    uv_ok = run([UV, "--version"], "which uv is this?", env=uv_env).returncode == 0
    recorded("uv_version")
    uv_ok = uv_ok and run([UV, "venv", SCRATCH / "uv-demo", "--python", PY], "create an empty environment from this interpreter",
                          env=uv_env).returncode == 0
if uv_ok:
    run([UV, "pip", "list", "--python", SCRATCH / "uv-demo" / "bin" / "python"], "list the packages of the new environment", env=uv_env)
    r = run([UV, "pip", "list", "--python", PY], "list the packages of this notebook's environment", env=uv_env, show=False)
    rows = r.stdout.splitlines()[2:]
    print(f"`uv pip list --python $PY` printed {len(rows)} packages; importlib.metadata counted {len(here)}")
    print("first three rows:", rows[:3])
    print("\npyvenv.cfg written by uv:")
    for key, value in read_cfg(SCRATCH / "uv-demo" / "pyvenv.cfg").items():
        print(f"  {key:30s} = {short(value)}")
else:
    print("path taken: RECORDED (uv is not installed or could not run here); the lesson's transcripts follow\n")
    for key in ("uv_version", "venv_create", "py_uvlist"):
        recorded(key)

# %% [markdown]
# **What to notice.** The cell says which path ran. On the live path, uv's environment has the same anatomy as
# section 5's: a `pyvenv.cfg` with the same `home`, plus a line recording the uv version that made it. The empty
# environment lists no packages, and uv's package count for this notebook's environment agrees with what
# `importlib.metadata` counted in section 8. Two tools, one source of truth: the `dist-info` folders on disk.

# %% [markdown]
# ## 12. Run the lesson's script, with the right and the wrong interpreter
#
# The lesson's entry 8 runs `code/day0/first_python.py`, which times a matrix multiplication with NumPy and prints
# which interpreter ran it. We run that file twice as a child process, with `OMP_NUM_THREADS=4` in the child's
# environment (entry 18): once with this notebook's interpreter and once with the empty environment's.
#
# **Say it aloud:** "`OMP_NUM_THREADS=4 python script.py` sets one environment variable for that one process."
#
# **Predict first:** what happens when the empty environment's Python runs a script that imports NumPy?

# %%
SCRIPT = CODE / "day0" / "first_python.py"
child_env = dict(os.environ, OMP_NUM_THREADS="4")
run([PY, SCRIPT], "the project's interpreter runs the lesson's script", cwd=ROOT, env=child_env)
r = run([ENV_PY, SCRIPT], "the empty environment's interpreter runs the same file", cwd=ROOT, env=child_env)
print("last line of the failure:", r.stderr.strip().splitlines()[-1])
recorded("py_script")

# %% [markdown]
# **What to notice.** The script prints `executable=`, so every result carries the answer to "which Python?". The
# same file fails under the empty environment at its `import numpy` line. The script did not change; the
# interpreter did. The `first_cell` value is a correctness witness: with the script's fixed seed it is the same
# number in the lesson's recording and here, while the timing differs from run to run.

# %% [markdown]
# ## 13. The lesson's 🔬 experiment: how does time grow with matrix size?
#
# Multiplying two `n × n` matrices takes about `2n³` arithmetic operations. If time grows like `n^k`, then
# `k = log(t2 / t1) / log(n2 / n1)` for two sizes; theory says `k = 3`. We import the lesson's `measure(size,
# repeats)` function (it warms up once, then returns the **median** of the timed repeats and the witness value)
# and compute `k` between neighbouring sizes.
#
# **Say it aloud:** "k is the slope of the timing curve on a log-log plot: log of the time ratio over log of the
# size ratio."
#
# **Predict first:** will the measured `k` from 300 to 600 be above or below 3?

# %%
SIZES, REPEATS = [100, 300, 600], 7                     # <- edit me
sys.path.insert(0, str(CODE / "day0"))
import first_python

rows = [(n, *first_python.measure(n, REPEATS)) for n in SIZES]
print("size  median_ms   first_cell")
for n, seconds, witness in rows:
    print(f"{n:4d}  {seconds * 1000:9.6f}  {witness:.6f}")
ks = []
for (n1, t1, _), (n2, t2, _) in zip(rows, rows[1:]):
    k = math.log(t2 / t1) / math.log(n2 / n1)
    ks.append(k)
    print(f"k({n1}->{n2}) = log({t2 * 1000:.4f} / {t1 * 1000:.4f}) / log({n2} / {n1}) = {k:.2f}   (theory: 3)")

reference = LESSON.split("The single run first recorded for this primer", 1)[1].split("```text", 1)[1].split("```", 1)[0]
print("\n--- the author's reference run, from the lesson:" + reference.rstrip())
ref_witness = {int(l.split()[0]): float(l.split()[2]) for l in reference.splitlines() if l[:1].isdigit()}
ref_ms = {int(l.split()[0]): float(l.split()[1]) for l in reference.splitlines() if l[:1].isdigit()}
ref_sizes = sorted(ref_ms)
print("exponents computed from the author's rows:",
      ", ".join(f"k({a}->{b}) = {math.log(ref_ms[b] / ref_ms[a]) / math.log(b / a):.2f}" for a, b in zip(ref_sizes, ref_sizes[1:])))
print("first_cell identical to the lesson's for every shared size:",
      all(abs(w - ref_witness[n]) < 1e-6 for n, _, w in rows if n in ref_witness))

fig, ax = plt.subplots(figsize=(5.5, 3.4))
ns, ts = [r[0] for r in rows], [r[1] * 1000 for r in rows]
ax.loglog(ns, ts, "o-", label="measured median")
ax.loglog(ns, [ts[-1] * (n / ns[-1]) ** 3 for n in ns], "k:", label="slope 3 through the largest size")
ax.set(xlabel="matrix size n", ylabel="milliseconds", title="Matrix multiplication time against size")
ax.legend()
plt.show()

# %% [markdown]
# **What to notice.** The witness column matches the lesson's exactly: same seed, same inputs, same arithmetic. The
# timings do not match and are not supposed to; they vary with the machine and with whatever else it is doing, so
# rerun this cell a few times and watch `k` move before you believe any single value. The dotted line is what pure
# `n³` growth would look like. The author's reference rows give exponents below 3 (printed above), and the lesson
# discusses why small matrices can cost more per operation than the arithmetic alone predicts.

# %% [markdown]
# ## Try it
#
# 1. **The base interpreter.** Run the one-command proof with the *system* Python that the environments link to.
#    Predict the boolean.
# 2. **`-c` versus a script.** What is `sys.path[0]` for `python -c ...`, and what is it when Python runs a script
#    file?
# 3. **`PYTHONPATH`.** Start a child with `PYTHONPATH` set to a folder. Where in `sys.path` does that folder land:
#    before or after `site-packages`?
# 4. **A bigger closure.** How many packages are in the dependency closure of `matplotlib`?
# 5. **Why the median?** Seven timing samples, one of them ten times slower. Compare mean and median.
#
# The answers follow; each one runs. Clean-up comes last.

# %% [markdown]
# **Answer 1.** `False`: for a plain installation `sys.prefix` and `sys.base_prefix` are the same folder.

# %%
BASE_PY = Path(sys.executable).resolve()
run([BASE_PY, "-c", "import sys; print(sys.executable); print(sys.prefix, sys.base_prefix); print(sys.prefix != sys.base_prefix)"],
    "the lesson's proof, asked of the system interpreter")

# %% [markdown]
# **Answer 2.** For `-c` it is the empty string, meaning the current directory. For a script it is the folder that
# contains the script. So the same `import helper` can succeed in one and fail in the other.

# %%
(SCRATCH / "scripts").mkdir()
(SCRATCH / "scripts" / "show_path.py").write_text("import sys\nprint(repr(sys.path[0]))\n")
run([ENV_PY, "-c", "import sys; print(repr(sys.path[0]))"], "sys.path[0] for -c")
run([ENV_PY, SCRATCH / "scripts" / "show_path.py"], "sys.path[0] for a script file")

# %% [markdown]
# **Answer 3.** Before: `PYTHONPATH` entries come right after the first entry and ahead of the standard library and
# `site-packages`, so they can shadow installed packages. Useful, and a common source of confusion.

# %%
(SCRATCH / "extra").mkdir()
r = run([ENV_PY, "-c", "import sys; [print(i, p) for i, p in enumerate(sys.path)]"], "sys.path with PYTHONPATH set",
        env=dict(os.environ, PYTHONPATH=str(SCRATCH / "extra")))
order = [l.split(" ", 1)[1] for l in r.stdout.splitlines()]
print("position of the PYTHONPATH folder:", order.index(str(SCRATCH / "extra")),
      "| position of site-packages:", next(i for i, p in enumerate(order) if p.endswith("site-packages")))

# %% [markdown]
# **Answer 4.** Reuse `closure` from section 9.

# %%
mpl = closure(["matplotlib"], verbose=False)
print("closure of matplotlib:", len(mpl), "packages")
print(", ".join(f"{name}=={version}" for name, version in sorted(mpl.items())))

# %% [markdown]
# **Answer 5.** The mean is dragged up by the one slow sample; the median, the middle value after sorting, ignores
# it. That is why the lesson's script reports the median.

# %%
samples = [1.0, 1.1, 0.9, 1.0, 10.0, 1.05, 0.95]
print("sorted samples:", sorted(samples))
print(f"mean   = {statistics.mean(samples):.3f}")
print(f"median = {statistics.median(samples):.3f}  (the 4th of 7 sorted values)")

# %% [markdown]
# ## Clean up
#
# Delete the scratch folder (both throwaway environments, the decoy file, the sample `pyproject.toml`, uv's scratch
# cache) and confirm it is gone. The project's `.venv` was only read, never changed.

# %%
print("contents of $SCRATCH before removal:", sorted(p.name for p in SCRATCH.iterdir()))
shutil.rmtree(SCRATCH)
print("scratch folder removed:", not SCRATCH.exists())
print("distributions in the project environment, counted again:", len(list(metadata.distributions())), "(was", str(len(here)) + ")")
