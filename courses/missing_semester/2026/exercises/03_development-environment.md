# 03: Development Environment and Tools — exercises and worked solutions

> [from docs] Exercise quotations: Anish Athalye, Jon Gjengset, Jose Javier Gonzalez Ortiz, MIT Missing Semester, 2026, CC BY-NC-SA 4.0. [Attribution and changes](../../README.md#attribution-and-licence).

**Program additions:** all solutions, explanations, limitations and transcripts. Quotations preserve source prose; invisible Jekyll comments are excluded. Scripts isolate writes in temporary directories and remove them afterward.

[Lecture](../lectures/03_development-environment.md).

## Exercise 1

> 1. Enable Vim mode in all the software you use that supports it, such as your editor and your shell, and use Vim mode for all your text editing for the next month. Whenever something seems inefficient, or when you think "there must be a better way", try Googling it, there probably is a better way.

**Program solution — limited.** Vim mode separates insertion from editing commands. Begin with h/j/k/l, i, Esc, w/b and dw, then log friction daily for a month.

**Limitation:** The shell and Vim configuration are executed; enabling every GUI app and a month of practice cannot be completed during this run.

[Runnable script](../solutions/03_development-environment/01.sh).

[run here] From the repository root:

```bash
bash courses/missing_semester/2026/solutions/03_development-environment/01.sh
```

Executed body:

```bash
printf 'set -o vi\n' >bashrc
bash --noprofile --norc -c 'source bashrc; set -o | sed -n "/^vi[[:space:]]/p"'
printf 'set number\nset relativenumber\n' >vimrc
vim -Nu vimrc -n -es +'set number?' +'set relativenumber?' +q
```

[run here] Captured stdout (exit 0):

```text
vi             	on
  number
  relativenumber
```

## Exercise 2

> 1. Complete a challenge from [VimGolf](https://www.vimgolf.com/).

**Program solution — limited.** Starting at the first line, w advances to the next word; ciw changes its inner word; the inserted replacement preserves surrounding text.

**Limitation:** A VimGolf-style challenge is executed locally; submitting a live VimGolf challenge requires interactive selection/account workflow and was not performed.

[Runnable script](../solutions/03_development-environment/02.sh).

[run here] From the repository root:

```bash
bash courses/missing_semester/2026/solutions/03_development-environment/02.sh
```

Executed body:

```bash
printf 'hello world\n' >input.txt
vim -Nu NONE -n -es input.txt +'normal! gg0wciwsemester' +'wq'
cat input.txt
printf 'hello semester\n' >expected.txt
cmp input.txt expected.txt && echo transformation-verified
```

[run here] Captured stdout (exit 0):

```text
hello semester
transformation-verified
```

## Exercise 3

> 1. Configure an IDE extension and language server for a project that you're working on. Ensure that all the expected functionality, such as jump-to-definition for library dependencies, works as expected. If you don't have code that you can use for this exercise, you can use some open-source project from GitHub (such as [this one](https://github.com/spf13/cobra)).

**Program solution — limited.** A language server supplies definitions, diagnostics and completion through a common editor protocol. Configure an already installed Python extension for this repository interpreter; use pathlib.Path as a dependency-definition smoke check.

**Limitation:** No GUI IDE or language server installation is permitted. Settings and the dependency source location are validated locally, but actual editor jump-to-definition integration remains untested.

[Runnable script](../solutions/03_development-environment/03.sh).

[run here] From the repository root:

```bash
bash courses/missing_semester/2026/solutions/03_development-environment/03.sh
```

Executed body:

```bash
"$PY" - <<'EOF'
import importlib.util,json
for name in ['pylsp','pyright','jedi']:
 print(name,'available:',importlib.util.find_spec(name) is not None)
config={'python.analysis.typeCheckingMode':'basic','editor.formatOnSave':True}
open('settings.json','w').write(json.dumps(config,indent=2)+'\n')
print(open('settings.json').read())
import inspect,pathlib
print('stdlib dependency definition:',inspect.getsourcefile(pathlib.Path))
EOF
```

[run here] Captured stdout (exit 0):

```text
pylsp available: False
pyright available: False
jedi available: True
{
  "python.analysis.typeCheckingMode": "basic",
  "editor.formatOnSave": true
}

stdlib dependency definition: /usr/lib/python3.13/pathlib/_local.py
```

## Exercise 4

> 1. Browse a list of IDE extensions and install one that seems useful to you.

**Program solution — limited.** An extensions.json recommendation makes an intended editor extension explicit and reviewable.

**Limitation:** Browsing/installing a GUI extension is outside the available headless environment and the no-install rule. The extension recommendation is saved and JSON-validated only.

[Runnable script](../solutions/03_development-environment/04.sh).

[run here] From the repository root:

```bash
bash courses/missing_semester/2026/solutions/03_development-environment/04.sh
```

Executed body:

```bash
printf '%s\n' 'Candidate extension: Python language support' 'Review publisher, permissions, diagnostics and completion before enabling.'
"$PY" - <<'EOF'
import json
recommendations={'recommendations':['ms-python.python']}
open('extensions.json','w').write(json.dumps(recommendations,indent=2)+'\n')
print(open('extensions.json').read())
EOF
"$PY" -c 'import json; assert json.load(open("extensions.json"))["recommendations"] == ["ms-python.python"]'
```

[run here] Captured stdout (exit 0):

```text
Candidate extension: Python language support
Review publisher, permissions, diagnostics and completion before enabling.
{
  "recommendations": [
    "ms-python.python"
  ]
}
```
