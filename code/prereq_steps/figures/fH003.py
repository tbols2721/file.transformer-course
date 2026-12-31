"""fH003.py -- figures for harness lesson 003 (commands, byte streams and process lifetimes).

make(outdir) draws every figure of the lesson into outdir and returns the paths. Importing this file
does nothing. When run as a script it writes the tracked copies into prereq/figures/.

Colours are from the Okabe-Ito colour-blind-safe set. Every colour difference is repeated by a line
style, a hatch pattern, a marker shape or a text label, so no information is carried by colour alone.
"""
from __future__ import annotations

from pathlib import Path

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
PURPLE = "#CC79A7"
GREY = "#777777"
PALE = "#F2F2F2"


def _box(ax, x, y, w, h, text, face=PALE, hatch=None, size=11, bold=False, edge="black", style="-"):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", facecolor=face,
                                edgecolor=edge, linewidth=1.5, hatch=hatch, linestyle=style))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
            fontweight="bold" if bold else "normal",
            bbox=dict(facecolor=face, edgecolor="none", pad=1.0) if hatch else None)


def _arrow(ax, start, end, color="black", style="-", text=None, text_xy=None, size=10, rad=0.0, ha="center"):
    from matplotlib.patches import FancyArrowPatch
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=18, color=color, linewidth=2,
                                 linestyle=style, connectionstyle=f"arc3,rad={rad}"))
    if text:
        x, y = text_xy if text_xy else ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
        ax.text(x, y, text, fontsize=size, color=color, ha=ha, va="center",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.0))


def argv_vs_shell(plt, path: Path, name: str = "report 1; touch INJECTED") -> Path:
    """Top: a command string cut by a shell into two commands. Bottom: an argv list with one element per box."""
    import shlex

    line = "show " + name
    lexer = shlex.shlex(line, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    tokens = list(lexer)
    fig, ax = plt.subplots(figsize=(11, 5.6))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.6)
    ax.axis("off")
    ax.set_title("The same file name, two transports: a shell re-cuts a string; argv keeps its boxes",
                 fontsize=13, fontweight="bold")
    ax.text(0.2, 5.0, "String form:", fontsize=12, fontweight="bold")
    ax.text(2.0, 5.0, repr(line), fontsize=12, family="monospace")
    ax.text(0.2, 4.45, "a shell cuts it at spaces and at ';' into these words:", fontsize=11)
    x = 0.3
    command = 1
    labelled = set()
    for token in tokens:
        w = 0.25 + 0.16 * len(token)
        if token == ";":
            ax.text(x + w / 2, 3.75, ";", fontsize=16, fontweight="bold", color=RED, ha="center", va="center")
            ax.text(x + w / 2, 4.2, "ends a\ncommand", fontsize=9, color=RED, ha="center", va="center")
            command += 1
        else:
            face = "#FBE3D6" if command > 1 else PALE
            _box(ax, x, 3.45, w, 0.6, token, face=face, hatch="//" if command > 1 else None, size=11)
            if command not in labelled:
                ax.text(x, 3.2, f"command {command} starts here", fontsize=9, ha="left", va="center")
                labelled.add(command)
        x += w + 0.15
    ax.text(x + 0.2, 3.75, "-> 2 commands run;\n   the second one\n   creates INJECTED", fontsize=11, color=RED,
            va="center")
    ax.text(0.2, 2.35, "List form:", fontsize=12, fontweight="bold")
    ax.text(2.0, 2.35, "[sys.executable, '-c', child, name]  (no shell anywhere)", fontsize=12,
            family="monospace")
    items = ["sys.executable", "'-c'", "child", repr(name)]
    labels = ["argv[0]", "argv[1]", "argv[2]", "argv[3]"]
    x = 0.3
    for item, label in zip(items, labels):
        w = 0.35 + 0.15 * len(item)
        _box(ax, x, 1.1, w, 0.65, item, face="#DCEFE8", size=11)
        ax.text(x + w / 2, 0.85, label, fontsize=10, ha="center", va="center")
        x += w + 0.25
    ax.text(x + 0.1, 1.42, "-> 1 program;\n   the name arrives\n   as ONE element", fontsize=11, color=GREEN,
            va="center")
    ax.text(0.2, 0.25, "Shaded with stripes: words a shell would run as a second command. "
            "Each box is one element of the argument list.", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def pipe_deadlock(plt, path: Path, capacity: int = 65536, stderr_bytes: int = 200000) -> Path:
    """Left: the wait-for cycle when the parent reads stdout to EOF first. Right: both pipes drained together."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    for ax in axes:
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        ax.axis("off")
    fig.suptitle("Read one pipe to the end first, and a full second pipe stops both processes",
                 fontsize=13, fontweight="bold")
    ax = axes[0]
    ax.set_title("Wrong order: read stdout to end of file, then stderr", fontsize=11)
    _box(ax, 0.3, 2.3, 2.6, 1.4, "PARENT\nblocked in\nstdout.read()", face="#FBE3D6", hatch="//")
    _box(ax, 7.1, 2.3, 2.6, 1.4, "CHILD\nblocked in\nwrite to stderr", face="#FBE3D6", hatch="//")
    _box(ax, 3.6, 4.2, 2.8, 0.9, "stdout pipe: empty\n(no end of file yet)", face=PALE, size=10)
    full = min(stderr_bytes, capacity)
    _box(ax, 3.6, 0.9, 2.8, 0.9, f"stderr pipe: FULL\n{full} of {capacity} bytes", face="#FFF1CC", size=10)
    _arrow(ax, (2.9, 3.4), (3.6, 4.6), color=BLUE, text="waits for\nend of file", text_xy=(2.6, 4.6), size=9)
    _arrow(ax, (6.4, 4.6), (7.4, 3.7), color=BLUE, style="--", text="needs the child to\nfinish or close stdout",
           text_xy=(8.2, 4.9), size=9)
    _arrow(ax, (7.4, 2.3), (6.4, 1.4), color=RED, text="waits for room", text_xy=(8.4, 1.4), size=9)
    _arrow(ax, (3.6, 1.4), (2.6, 2.3), color=RED, style="--", text="room needs the\nparent to read stderr",
           text_xy=(1.5, 1.2), size=9)
    ax.text(5.0, 3.0, "a cycle:\nnobody\nmoves", ha="center", va="center", fontsize=12, fontweight="bold", color=RED)
    ax = axes[1]
    ax.set_title("Repair: communicate() reads both pipes as data arrives", fontsize=11)
    _box(ax, 0.3, 2.3, 2.6, 1.4, "PARENT\nreads whichever\npipe is ready", face="#DCEFE8")
    _box(ax, 7.1, 2.3, 2.6, 1.4, "CHILD\nwrites, never\nwaits long", face="#DCEFE8")
    _box(ax, 3.6, 4.2, 2.8, 0.9, "stdout pipe\ndrained", face=PALE, size=10)
    _box(ax, 3.6, 0.9, 2.8, 0.9, "stderr pipe\ndrained", face=PALE, size=10)
    _arrow(ax, (7.1, 3.4), (6.4, 4.6), color=GREEN, text="writes", text_xy=(7.6, 4.5), size=9)
    _arrow(ax, (7.1, 2.6), (6.4, 1.4), color=GREEN, text="writes", text_xy=(7.6, 1.5), size=9)
    _arrow(ax, (3.6, 4.6), (2.9, 3.4), color=GREEN, text="reads", text_xy=(2.6, 4.6), size=9)
    _arrow(ax, (3.6, 1.4), (2.9, 2.6), color=GREEN, text="reads", text_xy=(2.6, 1.4), size=9)
    ax.text(5.0, 3.0, "no cycle:\nboth ends\nkeep moving", ha="center", va="center", fontsize=12,
            fontweight="bold", color=GREEN)
    fig.text(0.5, 0.02, "Solid arrow: 'is blocked waiting for'. Dashed arrow: 'which can only happen when'. "
             "Striped box: a blocked process.", ha="center", fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def capture_bound(plt, path: Path, B: int = 5, pieces=(2, 2, 2)) -> Path:
    """Stored count c and observed count after each read, against the quota line B."""
    c, observed, rows = 0, 0, [(0, 0, 0, False)]
    for i, k_offered in enumerate(pieces, start=1):
        request = min(65536, B - c + 1)
        k = min(k_offered, request)
        observed += k
        over = k > B - c
        c += min(k, B - c)
        rows.append((i, c, observed, over))
        if over or k == 0:
            break
    steps = [r[0] for r in rows]
    stored = [r[1] for r in rows]
    seen = [r[2] for r in rows]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.step(steps, seen, where="post", color=ORANGE, linewidth=2.5, linestyle="--", label="observed bytes (all reads)")
    ax.plot(steps, seen, "s", color=ORANGE, markersize=8)
    ax.step(steps, stored, where="post", color=BLUE, linewidth=2.5, label="stored bytes c")
    ax.plot(steps, stored, "o", color=BLUE, markersize=8)
    ax.axhline(B, color=GREY, linestyle=":", linewidth=2, label=f"quota B = {B}")
    for i, s, o, over in rows:
        ax.annotate(f"c={s}", (i, s), textcoords="offset points", xytext=(8, -16), fontsize=10, color=BLUE)
        if over:
            ax.annotate(f"read {i} saw byte {o}:\noverflow is now known;\nstop, truncated = True", (i, o),
                        textcoords="offset points", xytext=(-150, 18), fontsize=10, color=RED,
                        arrowprops=dict(arrowstyle="->", color=RED))
    ax.set_xlabel("read number (0 = before the first read)", fontsize=11)
    ax.set_ylabel("bytes", fontsize=11)
    ax.set_xticks(steps)
    ax.set_ylim(-0.5, max(seen) + 2.5)
    ax.set_title(f"The stored count never passes B; one extra observed byte proves overflow (B={B})",
                 fontsize=12, fontweight="bold")
    ax.legend(loc="upper left", fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def process_lifetime(plt, path: Path) -> Path:
    """State diagram: created -> running -> exited, not yet waited for (zombie) -> reaped."""
    fig, ax = plt.subplots(figsize=(12, 5.0))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5)
    ax.axis("off")
    ax.set_title("A child's lifetime as seen by its parent: the zombie state lasts until the parent waits",
                 fontsize=13, fontweight="bold")
    states = [(0.3, "CREATED\nfork; exec not\nyet finished", PALE, None),
              (3.3, "RUNNING\n/proc letter R or S\n(alive)", "#DCEFE8", None),
              (6.3, "EXITED, NOT WAITED\nzombie, letter Z\nstatus kept", "#FFF1CC", "//"),
              (9.3, "REAPED\nno /proc entry;\nPID may be reused", PALE, None)]
    for x, text, face, hatch in states:
        _box(ax, x, 2.0, 2.4, 1.4, text, face=face, hatch=hatch, size=10)
    _arrow(ax, (2.7, 2.7), (3.3, 2.7), text="exec\nsucceeds", text_xy=(3.0, 3.8), size=9)
    _arrow(ax, (5.7, 2.7), (6.3, 2.7), text="exit() or\nkilled by signal", text_xy=(6.0, 3.85), size=9)
    _arrow(ax, (8.7, 2.7), (9.3, 2.7), text="parent calls\nwait()/waitpid()", text_xy=(9.0, 3.85), size=9)
    ax.plot([7.0, 7.0, 8.0], [2.0, 1.35, 1.35], color=PURPLE, linewidth=2, linestyle="--")
    _arrow(ax, (8.0, 1.35), (8.0, 2.0), color=PURPLE, style="--")
    ax.text(7.5, 0.9, "waitid(..., WNOWAIT): look at the status;\nit stays; the state does not change",
            fontsize=9, color=PURPLE, ha="center", va="center")
    ax.text(0.3, 4.45, "Lesson 003's runner observes the exit with WNOWAIT, signals the group, and only then "
            "reaps.", fontsize=10)
    ax.text(0.3, 4.12, "While the child is a zombie its PID, which is also the group ID, cannot be reused.",
            fontsize=10)
    ax.text(0.3, 0.15, "Striped box: the state produced and observed in snippet H003-13. Dashed arrow: a "
            "look that changes nothing.", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def process_group(plt, path: Path) -> Path:
    """Who a signal reaches: kill() to the direct child against killpg() to its new group."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6))
    fig.suptitle("A timeout's kill() reaches one process; killpg() reaches the whole group it started",
                 fontsize=13, fontweight="bold")
    for ax, title, group_kill in ((axes[0], "p.kill(): SIGKILL to the direct child only", False),
                                  (axes[1], "os.killpg(pgid, SIGKILL): every member of the group", True)):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6.4)
        ax.axis("off")
        ax.set_title(title, fontsize=11)
        _box(ax, 3.3, 5.0, 3.4, 0.9, "runner (your Python)\nits own group", face=PALE, size=10)
        from matplotlib.patches import Rectangle
        ax.add_patch(Rectangle((1.0, 0.5), 8.0, 3.9, fill=False, edgecolor=BLUE, linewidth=2, linestyle="--"))
        ax.text(1.15, 0.62, "new session and group (start_new_session=True):\npgid = leader's PID",
                fontsize=9, color=BLUE, va="bottom")
        _box(ax, 3.3, 2.6, 3.4, 1.0, "leader (direct child)\npid = pgid", face="#FBE3D6", hatch="//", size=10)
        gc_face = "#FBE3D6" if group_kill else "#DCEFE8"
        _box(ax, 3.3, 1.2, 3.4, 0.9, "grandchild\nsame group", face=gc_face, hatch="//" if group_kill else None,
             size=10)
        _arrow(ax, (5.0, 5.0), (5.0, 3.6), text="starts", text_xy=(5.6, 4.35), size=9)
        _arrow(ax, (5.0, 2.6), (5.0, 2.1), text="starts", text_xy=(5.6, 2.35), size=9)
        ax.text(7.0, 3.1, "ENDED", fontsize=11, color=RED, fontweight="bold", va="center")
        ax.text(7.0, 1.65, "ENDED" if group_kill else "SURVIVES\n(orphan)", fontsize=11,
                color=RED if group_kill else GREEN, fontweight="bold", va="center")
    fig.text(0.5, 0.02, "Striped red box: ended by the signal. Plain green box: still running. A process that "
             "calls setsid() itself leaves this group and escapes both.", ha="center", fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def signal_timeline(plt, path: Path, grace: float = 1.0) -> Path:
    """Three children receive SIGTERM at t=0: default action, a cleanup handler, and SIG_IGN then SIGKILL."""
    fig, ax = plt.subplots(figsize=(11, 4.6))
    rows = [("default action", 0.02, "ends at once: returncode -15\nno cleanup ran", RED, "-"),
            ("handles SIGTERM", 0.05, "handler removes its file,\nexits: returncode 0", GREEN, "-"),
            ("ignores SIGTERM", grace, f"SIGKILL after {grace:g} s grace:\nreturncode -9, no cleanup", ORANGE, "--")]
    for i, (label, end, note, color, style) in enumerate(rows):
        y = 2 - i
        ax.plot([-0.3, 0], [y, y], color=GREY, linewidth=6, solid_capstyle="butt")
        ax.plot([0, end], [y, y], color=color, linewidth=6, linestyle=style, solid_capstyle="butt")
        ax.plot(end, y, marker="X", color="black", markersize=12)
        ax.text(end + 0.05, y + 0.22, note, fontsize=10, va="center")
    ax.axvline(0, color=BLUE, linewidth=2)
    ax.text(0.0, 2.65, "SIGTERM sent (t = 0)", color=BLUE, fontsize=10, ha="center")
    ax.axvline(grace, color=RED, linewidth=2, linestyle=":")
    ax.text(grace, 2.65, f"SIGKILL sent (t = {grace:g} s)", color=RED, fontsize=10, ha="center")
    ax.set_xlim(-0.4, grace + 1.1)
    ax.set_ylim(-1.0, 2.9)
    ax.set_yticks([2, 1, 0])
    ax.set_yticklabels([r[0] for r in rows], fontsize=11)
    ax.set_xlabel("time after SIGTERM (seconds)", fontsize=11)
    ax.set_title("SIGTERM asks; the child decides. SIGKILL cannot be caught, so no cleanup code runs",
                 fontsize=12, fontweight="bold")
    ax.text(-0.38, -0.85, "Grey: running before the signal. X: the process has ended. Dashed bar: SIGTERM ignored.\n"
            "The first two end within milliseconds; only the grace interval is drawn to scale.", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def make(outdir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    return [
        argv_vs_shell(plt, outdir / "H003_argv_vs_shell.png"),
        pipe_deadlock(plt, outdir / "H003_pipe_deadlock.png"),
        capture_bound(plt, outdir / "H003_capture_bound.png"),
        process_lifetime(plt, outdir / "H003_process_lifetime.png"),
        process_group(plt, outdir / "H003_process_group.png"),
        signal_timeline(plt, outdir / "H003_signal_timeline.png"),
    ]


if __name__ == "__main__":
    for p in make(Path(__file__).resolve().parents[3] / "prereq" / "figures"):
        print(p.name)
