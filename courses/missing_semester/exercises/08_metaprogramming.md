# 08: Metaprogramming — exercises and worked solutions

> [from docs] Exercise quotations: Anish Athalye, Jon Gjengset, Jose Javier Gonzalez Ortiz, MIT Missing Semester, 2020, CC BY-NC-SA 4.0. [Attribution and changes](../README.md#attribution-and-licence).

**Program additions:** every explanation, solution, limitation and run transcript below. The quotations retain original wording; only local link destinations change. Nested questions are kept together. Upstream Jekyll comments were not visible exercises and are excluded.

[Lecture](../lectures/08_metaprogramming.md) · [Map](../MAP.md) · [Run conventions](../README.md#running-the-exercises-and-drills)

## Exercise 1

>  1. Most makefiles provide a target called `clean`. This isn't intended
>     to produce a file called `clean`, but instead to clean up any files
>     that can be re-built by make. Think of it as a way to "undo" all of
>     the build steps. Implement a `clean` target for the `paper.pdf`
>     `Makefile` above. You will have to make the target
>     [phony](https://www.gnu.org/software/make/manual/html_node/Phony-Targets.html).
>     You may find the [`git
>     ls-files`](https://git-scm.com/docs/git-ls-files) subcommand useful.
>     A number of other very common make targets are listed
>     [here](https://www.gnu.org/software/make/manual/html_node/Standard-Targets.html#Standard-Targets).

**Program solution — solved.** A phony target always runs even if a file named clean exists. Delete only known generated outputs; a blanket deletion of untracked files can destroy data. Keep paper.tex, plot.py, and .dat inputs.

[Runnable script](../solutions/08_metaprogramming/08-01.sh). Inspect it first; the launcher creates a temporary work directory and HOME, then removes them. Variables `$COURSE` and `$PY` name the local course and Python interpreter.

[run here] From the repository root:

```bash
bash courses/missing_semester/solutions/run.sh 08-01
```

Executed body:

```bash
cp "$COURSE/solutions/08_metaprogramming/Makefile" Makefile
touch clean paper.pdf paper.aux paper.log plot-data.png paper.tex data.dat plot.py
make clean
for f in paper.tex data.dat plot.py; do test -f "$f"; done
test ! -e paper.pdf; test ! -e plot-data.png
printf 'generated outputs removed; sources retained despite a file named clean
'
```

[run here] Captured stdout (exit 0):

```text
rm -f -- paper.pdf paper.aux paper.log plot-*.png
generated outputs removed; sources retained despite a file named clean
```

## Exercise 2

>  2. Take a look at the various ways to specify version requirements for
>     dependencies in [Rust's build
>     system](https://doc.rust-lang.org/cargo/reference/specifying-dependencies.html).
>     Most package repositories support similar syntax. For each one
>     (caret, tilde, wildcard, comparison, and multiple), try to come up
>     with a use-case in which that particular kind of requirement makes
>     sense.

**Program solution — solved.** Caret `^1.2.3` accepts compatible 1.x releases below 2; `^0.2.3` stops below 0.3. Tilde `~1.2.3` accepts patches below 1.3. Wildcard `1.*` permits all 1.x versions. Comparison `>=1.2.3` sets a lower bound but alone permits breaking upgrades. Multiple requirements `>=1.2.3, <1.5.0` cap a known regression. Use caret for compatible libraries, tilde for conservative patch upgrades, wildcard for a major API family, comparison for a required fix, and combined bounds for a temporary compatibility window. Prereleases have additional rules; the demonstration deliberately excludes them.

[Runnable script](../solutions/08_metaprogramming/08-02.sh). Inspect it first; the launcher creates a temporary work directory and HOME, then removes them. Variables `$COURSE` and `$PY` name the local course and Python interpreter.

[run here] From the repository root:

```bash
bash courses/missing_semester/solutions/run.sh 08-02
```

Executed body:

```bash
"$PY" - <<'END'
versions=[(1,2,2),(1,2,3),(1,2,9),(1,3,0),(1,5,0),(2,0,0)]
rules={'caret':lambda v:(1,2,3)<=v<(2,0,0),'tilde':lambda v:(1,2,3)<=v<(1,3,0),'wildcard':lambda v:v[0]==1,'comparison':lambda v:v>=(1,2,3),'multiple':lambda v:(1,2,3)<=v<(1,5,0)}
for name,rule in rules.items(): print(name,['.'.join(map(str,v)) for v in versions if rule(v)])
END
```

[run here] Captured stdout (exit 0):

```text
caret ['1.2.3', '1.2.9', '1.3.0', '1.5.0']
tilde ['1.2.3', '1.2.9']
wildcard ['1.2.2', '1.2.3', '1.2.9', '1.3.0', '1.5.0']
comparison ['1.2.3', '1.2.9', '1.3.0', '1.5.0', '2.0.0']
multiple ['1.2.3', '1.2.9', '1.3.0']
```

## Exercise 3

>  3. Git can act as a simple CI system all by itself. In `.git/hooks`
>     inside any git repository, you will find (currently inactive) files
>     that are run as scripts when a particular action happens. Write a
>     [`pre-commit`](https://git-scm.com/docs/githooks#_pre_commit) hook
>     that runs `make paper.pdf` and refuses the commit if the `make`
>     command fails. This should prevent any commit from having an
>     unbuildable version of the paper.

**Program solution — solved.** A hook refuses a commit by returning nonzero. `exec` preserves make’s exit status. This direct invocation tests failure propagation without creating a commit or requiring a TeX installation. A production hook should build staged content, since working-tree content can differ from the proposed commit.

[Runnable script](../solutions/08_metaprogramming/08-03.sh). Inspect it first; the launcher creates a temporary work directory and HOME, then removes them. Variables `$COURSE` and `$PY` name the local course and Python interpreter.

[run here] From the repository root:

```bash
bash courses/missing_semester/solutions/run.sh 08-03
```

Executed body:

```bash
cp "$COURSE/solutions/08_metaprogramming/pre-commit" pre-commit
printf 'paper.pdf:
	@false
' >Makefile
if sh pre-commit; then exit 1; else printf 'failed build rejected by hook
'; fi
printf 'paper.pdf:
	@touch paper.pdf
' >Makefile
sh pre-commit; test -f paper.pdf; printf 'successful build accepted by hook
'
```

[run here] Captured stdout (exit 0):

```text
failed build rejected by hook
successful build accepted by hook
```

Captured stderr (kept separate):

```text
make: *** [Makefile:2: paper.pdf] Error 1
```

## Exercise 4

>  4. Set up a simple auto-published page using [GitHub
>     Pages](https://pages.github.com/).
>     Add a [GitHub Action](https://github.com/features/actions) to the
>     repository to run `shellcheck` on any shell files in that
>     repository (here is [one way to do
>     it](https://github.com/marketplace/actions/shellcheck)). Check that
>     it works!

**Program solution — limited (unverified portions below).** A static Pages deployment can use a branch containing index.html; enable that branch in repository Pages settings. The accompanying workflow checks shell files on push/PR. Its local core command is tested here. Hosted execution and action versions are unverified; read the workflow before enabling it.

**Limitation (unverified):** No GitHub Pages deployment or Actions run occurred. The workflow and page are prepared, not published.

[Runnable script](../solutions/08_metaprogramming/08-04.sh). Inspect it first; the launcher creates a temporary work directory and HOME, then removes them. Variables `$COURSE` and `$PY` name the local course and Python interpreter.

[run here] From the repository root:

```bash
bash courses/missing_semester/solutions/run.sh 08-04
```

Executed body:

```bash
cp "$COURSE/solutions/07_debugging-profiling/playlist.sh" example.sh
find . -type f -name '*.sh' -print0 | xargs -0 -r shellcheck
cat "$COURSE/solutions/08_metaprogramming/site/index.html"
```

[run here] Captured stdout (exit 0):

```text
<h1>My tool practice</h1>
<p>A static page ready for a Pages branch.</p>
```

## Exercise 5

>  5. [Build your
>     own](https://help.github.com/en/actions/automating-your-workflow-with-github-actions/building-actions)
>     GitHub action to run [`proselint`](https://github.com/amperser/proselint) or
>     [`write-good`](https://github.com/btford/write-good) on all the
>     `.md` files in the repository. Enable it in your repository, and
>     check that it works by filing a pull request with a typo in it.

**Program solution — limited (unverified portions below).** Place action.yml under `.github/actions/prose/`, and the calling workflow under `.github/workflows/`. The composite action uses the job’s installed proselint. A PR with “very unique” should trigger a style complaint; verify the tool’s actual exit status before treating it as a merge gate. Installation is shown only for a future hosted job.

**Limitation (unverified):** No dependency installation or pull request occurred. The custom action and caller are supplied; hosted validation remains unverified.

[Runnable script](../solutions/08_metaprogramming/08-05.sh). Inspect it first; the launcher creates a temporary work directory and HOME, then removes them. Variables `$COURSE` and `$PY` name the local course and Python interpreter.

[run here] From the repository root:

```bash
bash courses/missing_semester/solutions/run.sh 08-05
```

Executed body:

```bash
if command -v proselint >/dev/null; then proselint --version; else printf 'proselint unavailable; hosted workflow unverified
'; fi
cat "$COURSE/solutions/08_metaprogramming/prose-action/action.yml"
```

[run here] Captured stdout (exit 0):

```text
proselint unavailable; hosted workflow unverified
name: Prose check
description: Run an already-provisioned proselint on Markdown
runs:
  using: composite
  steps:
    - shell: bash
      run: find . -type f -name '*.md' -print0 | xargs -0 -r proselint
```

