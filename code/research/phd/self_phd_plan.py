"""Self-directed PhD planner, gate checker and schedule-slip experiment (PhD course, Part 4).

You fill one small YAML file (start from templates/self_phd.yaml); this script turns it into a
dated plan with observable gates and then checks, month after month, whether the evidence for
each gate exists:

    .venv/bin/python code/research/phd/self_phd_plan.py --init            # copy templates (never overwrites)
    .venv/bin/python code/research/phd/self_phd_plan.py                   # validate + write the dated plan
    .venv/bin/python code/research/phd/self_phd_plan.py --check           # which gates are met / overdue
    .venv/bin/python code/research/phd/self_phd_plan.py --check --gate G0 # the Part 4 done-when
    .venv/bin/python code/research/phd/self_phd_plan.py --simulate        # the Part 4 Do experiment

Defaults: --config work/phd/self_phd.yaml, --out work/phd/self_phd_plan.md.
`--out -` prints the plan to stdout. The script refuses any --out under runs/
(author evidence); the author's reference plan was produced with `--out -` and redirected.

What --check can and cannot establish: it verifies that each evidence file exists, is not an
unfilled template (no TODO, ____ or {{...}} markers), meets a size or entry count, contains the
required strings, and (for the thesis statement) is not a copy of the author's reference. It does
not judge quality. Quality is what the external reviewers named in your plan are for.

Paths inside the config are relative to --root (default: the repository root). JSON configs are
accepted too (use a .json file) if PyYAML is unavailable. No network access is used.
"""
from __future__ import annotations

import argparse
import calendar
import datetime as dt
import glob
import hashlib
import json
import math
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TEMPLATES = Path(__file__).resolve().parent / "templates"
DEFAULT_CONFIG = "work/phd/self_phd.yaml"
DEFAULT_OUT = "work/phd/self_phd_plan.md"
REFERENCE_REL = "runs/research/reference"
PLACEHOLDER = re.compile(r"TODO|____|\{\{[^}]*\}\}")
INIT_FILES = {  # template -> reader copy
    "self_phd.yaml": "work/phd/self_phd.yaml",
    "thesis_statement.md": "work/phd/thesis_statement.md",
    "annual_review.md": "work/phd/annual_review_template.md",
}


# --------------------------------------------------------------------------- loading
def load_config(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        return json.loads(text)
    try:
        import yaml  # PyYAML
    except ImportError as exc:  # pragma: no cover - PyYAML is in the project venv
        raise SystemExit(f"PyYAML is not installed; convert {path} to JSON (same keys) and pass that file") from exc
    cfg = yaml.safe_load(text)
    if not isinstance(cfg, dict):
        raise SystemExit(f"{path}: expected a mapping at the top level")
    return cfg


def sha256_text(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def as_date(value) -> dt.date:
    if isinstance(value, dt.date):
        return value
    return dt.date.fromisoformat(str(value))


def add_months(start: dt.date, months: int) -> dt.date:
    """Calendar month arithmetic; the day is clamped to the target month's length."""
    y, m = divmod(start.month - 1 + int(months), 12)
    year, month = start.year + y, m + 1
    return dt.date(year, month, min(start.day, calendar.monthrange(year, month)[1]))


def has_placeholder(value) -> bool:
    return isinstance(value, str) and bool(PLACEHOLDER.search(value))


# --------------------------------------------------------------------------- validation
def _walk(node, where: str = ""):
    """Yield (key path, value) for every scalar in the config."""
    if isinstance(node, dict):
        for k, v in node.items():
            yield from _walk(v, f"{where}.{k}" if where else str(k))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            label = v.get("id") if isinstance(v, dict) and "id" in v else i
            yield from _walk(v, f"{where}[{label}]")
    else:
        yield where, node


def validate(cfg: dict) -> list[str]:
    """Return a list of problems; an empty list means the plan can be generated."""
    errs: list[str] = []
    person = cfg.get("person") or {}
    if not person.get("name") or has_placeholder(person.get("name")):
        errs.append("person.name is not filled")
    hours = person.get("hours_per_week")
    if not isinstance(hours, (int, float)) or not 1 <= hours <= 80:
        errs.append("person.hours_per_week must be a number between 1 and 80")
    try:
        as_date(cfg.get("start_date"))
    except (TypeError, ValueError):
        errs.append("start_date must be an ISO date (YYYY-MM-DD)")
    dur = cfg.get("duration_months")
    if not isinstance(dur, int) or not 24 <= dur <= 36:
        errs.append("duration_months must be an integer from 24 to 36")
        dur = 36
    thesis = cfg.get("thesis")
    if not isinstance(thesis, str) or has_placeholder(thesis) or len(thesis.split()) < 12:
        errs.append("thesis is not filled (one sentence, at least 12 words)")

    projects = cfg.get("projects") or []
    if len(projects) != 3:
        errs.append(f"projects: expected exactly 3 connected projects, found {len(projects)}")
    seen = set()
    for p in projects:
        pid = p.get("id", "?")
        if pid in seen:
            errs.append(f"project {pid}: duplicate id")
        seen.add(pid)
        for key in ("title", "question", "contribution"):
            if not p.get(key) or has_placeholder(p.get(key)):
                errs.append(f"project {pid}: {key} is not filled")
        s, e = p.get("start_month"), p.get("end_month")
        if not (isinstance(s, int) and isinstance(e, int) and 0 <= s < e <= dur):
            errs.append(f"project {pid}: need 0 <= start_month < end_month <= duration_months")
        if not p.get("chapters"):
            errs.append(f"project {pid}: list the program chapters it builds on")

    gates = cfg.get("gates") or []
    if not gates:
        errs.append("gates: none defined")
    last = -1
    ids = set()
    for g in gates:
        gid = g.get("id", "?")
        if gid in ids:
            errs.append(f"gate {gid}: duplicate id")
        ids.add(gid)
        mon = g.get("month")
        if not isinstance(mon, int) or not 0 <= mon <= dur:
            errs.append(f"gate {gid}: month must be an integer in [0, duration_months]")
            continue
        if mon < last:
            errs.append(f"gate {gid}: gates must be listed in month order")
        last = mon
        if not g.get("evidence"):
            errs.append(f"gate {gid}: no evidence listed (a gate without evidence is a wish)")
        for item in g.get("evidence") or []:
            path = item if isinstance(item, str) else (item or {}).get("path")
            if not path:
                errs.append(f"gate {gid}: evidence item without a path")
    decisions = [g for g in gates if g.get("kind") == "decision"]
    if len(decisions) != 1:
        errs.append("gates: exactly one gate must have kind: decision (the month-18 decision point)")
    if gates and isinstance(gates[-1].get("month"), int) and gates[-1]["month"] != dur:
        errs.append("gates: the last gate (the defense) must fall at duration_months")

    reported = re.compile(r"^(person\.name|thesis|projects\[[^\]]+\]\.(title|question|contribution))$")
    for where, value in _walk(cfg):
        if has_placeholder(value) and not reported.match(where):
            errs.append(f"{where}: still a placeholder")

    budget = compute_budget(cfg)
    c = cfg.get("compute") or {}
    if budget["spark_hours"] > float(c.get("spark_hours_ceiling", math.inf)):
        errs.append(f"compute: planned {budget['spark_hours']:.1f} local-machine hours exceed the ceiling "
                    f"{c.get('spark_hours_ceiling')}")
    if budget["cloud_usd"] > float(c.get("cloud_usd_ceiling", math.inf)):
        errs.append(f"compute: planned ${budget['cloud_usd']:.0f} cloud spend exceeds the ceiling "
                    f"${c.get('cloud_usd_ceiling')}")
    for row in budget["rows"]:
        if row.get("error"):
            errs.append(row["error"])
    return errs


# --------------------------------------------------------------------------- compute arithmetic
def compute_budget(cfg: dict) -> dict:
    """Hours = runs x (tokens/throughput or minutes) x overhead; cost = hours x hourly rate.

    Throughputs come from the config's `machines` table, each with a cited source; the overhead
    factor (setup, evaluation, failed runs) is a stated assumption, not a measurement.
    """
    c = cfg.get("compute") or {}
    machines = c.get("machines") or {}
    overhead = float(c.get("overhead", 1.0))
    rows, spark_h, cloud_h, cloud_usd = [], 0.0, 0.0, 0.0
    for p in cfg.get("projects") or []:
        for job in p.get("jobs") or []:
            m = machines.get(job.get("machine"))
            row = {"project": p.get("id"), "job": job.get("name", "?"), "machine": job.get("machine")}
            if m is None:
                row["error"] = f"project {p.get('id')} job {row['job']}: unknown machine {job.get('machine')!r}"
                rows.append(row)
                continue
            runs = float(job.get("runs", 1))
            if "minutes_per_run" in job:
                hours = runs * float(job["minutes_per_run"]) / 60.0
                row["basis"] = f"{job['runs']} x {job['minutes_per_run']} min"
            else:
                tps = float(job.get("tok_per_s", m.get("tok_per_s", 0)))
                if tps <= 0:
                    row["error"] = f"job {row['job']}: no throughput (tok_per_s) for machine {job.get('machine')}"
                    rows.append(row)
                    continue
                hours = runs * float(job["tokens_per_run"]) / tps / 3600.0
                row["basis"] = f"{job['runs']} x {float(job['tokens_per_run']):.3g} tok @ {tps:,.0f} tok/s"
            hours *= overhead
            rate = float(m.get("usd_per_hour", 0.0))
            row.update(hours=hours, usd=hours * rate)
            if rate > 0:
                cloud_h += hours
                cloud_usd += hours * rate
            else:
                spark_h += hours
            rows.append(row)
    return {"rows": rows, "spark_hours": spark_h, "cloud_hours": cloud_h, "cloud_usd": cloud_usd,
            "overhead": overhead}


def render_budget(cfg: dict) -> str:
    b = compute_budget(cfg)
    c = cfg.get("compute") or {}
    lines = ["| Project | Job | Machine | Basis | Hours (x{:.2g} overhead) | Cost (USD) |".format(b["overhead"]),
             "|---|---|---|---|---:|---:|"]
    for r in b["rows"]:
        if r.get("error"):
            continue
        lines.append(f"| {r['project']} | {r['job']} | {r['machine']} | {r['basis']} | {r['hours']:.1f} | {r['usd']:.0f} |")
    local_names = {r["machine"] for r in b["rows"] if not r.get("error") and r["usd"] == 0}
    local_label = "Spark (local)" if local_names == {"spark"} else "Local machines"
    lines.append(f"| **total** | | {local_label} | | **{b['spark_hours']:.1f}** of {c.get('spark_hours_ceiling', '-')} ceiling | 0 |")
    lines.append(f"| **total** | | cloud | | **{b['cloud_hours']:.1f}** | **{b['cloud_usd']:.0f}** of {c.get('cloud_usd_ceiling', '-')} ceiling |")
    srcs = [f"- `{k}`: {v.get('tok_per_s', '-')} tok/s, ${v.get('usd_per_hour', 0)}/h — {v.get('source', 'no source given')}"
            for k, v in (c.get("machines") or {}).items()]
    return "\n".join(lines + ["", "Throughput and price sources (from the config):", *srcs])


# --------------------------------------------------------------------------- plan rendering
def gate_dates(cfg: dict) -> list[tuple[dict, dt.date]]:
    start = as_date(cfg["start_date"])
    return [(g, add_months(start, g["month"])) for g in cfg["gates"]]


def _evidence_path(item) -> str:
    return item if isinstance(item, str) else item["path"]


def render_plan(cfg: dict, config_path: str, config_sha: str) -> str:
    start = as_date(cfg["start_date"])
    dur = cfg["duration_months"]
    person = cfg["person"]
    out = [f"# Self-directed PhD plan: {person['name']}",
           "",
           f"Generated by `code/research/phd/self_phd_plan.py` from `{config_path}`. Regenerate after every edit; "
           "`--check` reports a stale plan. Dates are calendar months from the start date.",
           "",
           f"config_sha256: {config_sha}",
           "",
           f"- Start: {start.isoformat()} · duration: {dur} months · defense gate: {add_months(start, dur).isoformat()}",
           f"- Sustained research hours per week: {person['hours_per_week']}",
           "",
           "## Thesis statement (one sentence)",
           "",
           f"> {' '.join(str(cfg['thesis']).split())}",
           "",
           "## Gates (each is observable: files someone else can open)",
           "",
           "| Gate | PhD analogue | Month | Date | Program chapters | Evidence that must exist | Checked by |",
           "|---|---|---:|---|---|---|---|"]
    for g, d in gate_dates(cfg):
        ev = "<br>".join(f"`{_evidence_path(i)}`" for i in g["evidence"])
        chapters = ", ".join(str(c) for c in g.get("chapters", []))
        name = g.get("name", g["id"]) + (" **(decision point)**" if g.get("kind") == "decision" else "")
        out.append(f"| {g['id']} {name} | {g.get('analogue', '')} | {g['month']} | {d.isoformat()} | {chapters} | {ev} | {g.get('checked_by', '')} |")
    out += ["", "## Projects (three connected contributions)", "",
            "| Id | Title | Months | Dates | Builds on chapters | Contribution to the thesis | Public outputs |",
            "|---|---|---|---|---|---|---|"]
    for p in cfg["projects"]:
        out.append(f"| {p['id']} | {p['title']} | {p['start_month']}–{p['end_month']} | "
                   f"{add_months(start, p['start_month']).isoformat()} → {add_months(start, p['end_month']).isoformat()} | "
                   f"{', '.join(str(c) for c in p['chapters'])} | {' '.join(str(p['contribution']).split())} | "
                   f"{'; '.join(p.get('outputs', []))} |")
    out += [""]
    for p in cfg["projects"]:
        out += [f"**{p['id']} question.** {' '.join(str(p['question']).split())}", ""]
        if p.get("kill_rule"):
            out += [f"*Stop or narrow if:* {' '.join(str(p['kill_rule']).split())}", ""]

    reading = cfg.get("reading") or {}
    target = int(reading.get("papers_year1", 100))
    gates_by_month: dict[int, list[str]] = {}
    for g in cfg["gates"]:
        gates_by_month.setdefault(g["month"], []).append(g["id"])
    out += ["## Month by month", "",
            f"Reading target: {target} papers in year 1, logged in `{reading.get('log', 'work/phd/reading_log.md')}` "
            f"({target / 12:.1f} per month), then {reading.get('papers_per_month_after', 4)} per month.",
            "",
            "| Month | Date | Active projects | Gate due | Cumulative papers (target) | Review |",
            "|---:|---|---|---|---:|---|"]
    for m in range(dur + 1):
        active = [p["id"] for p in cfg["projects"] if p["start_month"] <= m < p["end_month"]]
        papers = round(target * min(m, 12) / 12) + max(0, m - 12) * int(reading.get("papers_per_month_after", 4))
        review = "annual review" if m in (12, 24, 36) else ("quarterly self-review" if m % 3 == 0 and m else "monthly re-score")
        out.append(f"| {m} | {add_months(start, m).isoformat()} | {', '.join(active) or '—'} | "
                   f"{', '.join(gates_by_month.get(m, [])) or ''} | {papers} | {review if m else 'start'} |")

    out += ["", "## Feedback system (advisor substitutes)", "",
            "| Role | Who or where | Cadence | What you bring |", "|---|---|---|---|"]
    for a in cfg.get("advisors") or []:
        out.append(f"| {a.get('role', '')} | {a.get('who', '')} | {a.get('cadence', '')} | {a.get('bring', '')} |")

    out += ["", "## Compute budget", "", render_budget(cfg)]

    dec = next(g for g in cfg["gates"] if g.get("kind") == "decision")
    out += ["", f"## Decision point: month {dec['month']} ({add_months(start, dec['month']).isoformat()})", ""]
    for opt in dec.get("options", []):
        out.append(f"- **{opt.get('choice', '')}** if {' '.join(str(opt.get('when', '')).split())}")
    out += ["", "Write the decision memo before the date, from the evidence the gates hold, not from mood.", ""]
    return "\n".join(out)


# --------------------------------------------------------------------------- evidence checking
def count_entries(text: str) -> int:
    """Markdown list items plus table data rows (header and separator rows excluded)."""
    n = 0
    lines = text.splitlines()
    for i, line in enumerate(lines):
        s = line.strip()
        if re.match(r"^([-*+]|\d+\.)\s+\S", s):
            n += 1
        elif s.startswith("|") and not re.match(r"^\|[\s:|-]+\|?$", s):
            nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
            if not re.match(r"^\|[\s:|-]+\|?$", nxt):  # not a header row
                n += 1
    return n


def _shingles(text: str, k: int = 5) -> set:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(words[i:i + k]) for i in range(max(0, len(words) - k + 1))}


def evidence_status(item, root: Path) -> tuple[bool, str]:
    spec = {"path": item} if isinstance(item, str) else dict(item)
    rel = spec["path"]
    matches = sorted(glob.glob(str(root / rel))) if any(ch in rel for ch in "*?[") else [str(root / rel)]
    files = []
    for m in matches:
        p = Path(m)
        if p.is_dir():
            files += [q for q in sorted(p.rglob("*")) if q.is_file()]
        elif p.is_file():
            files.append(p)
    if not files:
        return False, "missing"
    texts = []
    for f in files:
        try:
            body = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            body = ""
        if f.suffix in (".md", ".yaml", ".yml", ".txt", ".json") and not spec.get("allow_placeholders"):
            hit = PLACEHOLDER.search(body)
            if hit:
                return False, f"unfilled template marker {hit.group(0)!r} in {f.name}"
        texts.append(body)
    text = "\n".join(texts)
    words = len(text.split())
    if words < int(spec.get("min_words", 1)):
        return False, f"{words} words < {spec['min_words']}"
    if "min_entries" in spec and count_entries(text) < int(spec["min_entries"]):
        return False, f"{count_entries(text)} entries < {spec['min_entries']}"
    for needle in spec.get("contains", []) or []:
        if needle.lower() not in text.lower():
            return False, f"does not contain {needle!r}"
    ref = spec.get("differs_from")
    if ref and (root / ref).is_file():
        a, b = _shingles(text), _shingles((root / ref).read_text(encoding="utf-8"))
        if a and b and len(a & b) / len(a) > 0.5:
            return False, f"more than half of its 5-word phrases copy {ref}; write it in your own words"
    return True, "ok"


def check(cfg: dict, root: Path, config_path: Path, plan_path: Path, as_of: dt.date,
          only: str | None = None) -> tuple[list[str], int]:
    lines: list[str] = []
    errs = validate(cfg)
    if errs:
        lines += ["config: INVALID"] + [f"  - {e}" for e in errs]
    else:
        shown = config_path.relative_to(root) if config_path.is_relative_to(root) else config_path
        lines.append(f"config: valid ({shown})")
    sha = sha256_text(config_path)
    if not plan_path.is_file():
        plan_state = "MISSING"
    elif f"config_sha256: {sha}" in plan_path.read_text(encoding="utf-8"):
        plan_state = "current"
    else:
        plan_state = "STALE (regenerate it)"
    lines.append(f"plan: {plan_state} ({plan_path.relative_to(root) if plan_path.is_relative_to(root) else plan_path})")
    if errs:
        return lines, 1
    met = overdue = 0
    rows = gate_dates(cfg)
    if only:
        rows = [(g, d) for g, d in rows if g["id"] == only]
        if not rows:
            return lines + [f"no gate with id {only}"], 2
    for g, d in rows:
        results = [(i, *evidence_status(i, root)) for i in g["evidence"]]
        ok = all(r[1] for r in results)
        due = d <= as_of
        state = "MET" if ok else ("NOT MET, OVERDUE" if due else "not met (not due)")
        met += ok
        overdue += (due and not ok)
        lines.append(f"{g['id']} {g.get('name', '')}  due {d.isoformat()}  {state}")
        for item, good, why in results:
            lines.append(f"    [{'x' if good else ' '}] {_evidence_path(item)}{'' if good else '  <- ' + why}")
    lines.append(f"as of {as_of.isoformat()}: gates met {met}/{len(rows)}; overdue {overdue}")
    failed = overdue > 0 or plan_state != "current" or (only is not None and met < len(rows))
    return lines, 1 if failed else 0


# --------------------------------------------------------------------------- the Do experiment
def simulate(cfg: dict, trials: int, medians: list[float], sigmas: list[float], buffer: float,
             cap: float, seed: int, history: int = 5) -> list[dict]:
    """Monte Carlo of gate slip under three control policies (assumption-driven; see the chapter).

    Segment i (between consecutive gates) is planned to take d_i months; the realised duration is
    d_i x F_i with F_i ~ LogNormal(ln(median), sigma), independent across segments, and gates are
    sequential (work for a gate starts when the previous gate is met). `median` is the median of F;
    its mean is median * exp(sigma**2 / 2), reported as `mean_F` (sample mean). median=1 is
    "median-one" (typical segment on time), not mean-unbiased; median=exp(-sigma**2/2) gives a
    mean-one factor. Policies:
      plan    : scope each segment to fill its whole d_i.
      buffer  : scope each segment to d_i / (1 + buffer), keeping the same calendar.
      narrow  : scope to d_i, but at each gate cut scope so no segment exceeds cap x d_i.
      calib   : measure your own overrun on `history` past tasks (same distribution), divide every
                segment's scope by that estimated median, then keep the buffer as well (dividing
                by the median restores a median-one plan; the mean still exceeds the plan).
    """
    import numpy as np

    gates = cfg["gates"]
    months = np.array([g["month"] for g in gates], dtype=float)
    d = np.diff(months)  # planned segment lengths, gate 1..n
    dec_idx = next(i for i, g in enumerate(gates) if g.get("kind") == "decision")
    rows = []
    for med in medians:
        for sig in sigmas:
            rng = np.random.default_rng(seed)  # common random numbers across policies
            F = np.exp(np.log(med) + sig * rng.standard_normal((trials, len(d))))
            past = np.log(med) + sig * rng.standard_normal((trials, history))
            m_hat = np.exp(past.mean(axis=1, keepdims=True))  # your measured median overrun
            for policy in ("plan", "buffer", "narrow", "calib"):
                if policy == "plan":
                    seg = d * F
                    narrowed, scope = 0.0, 1.0
                elif policy == "buffer":
                    seg = d / (1 + buffer) * F
                    narrowed, scope = 0.0, 1 / (1 + buffer)
                elif policy == "narrow":
                    seg = d * np.minimum(F, cap)
                    narrowed = float((F > cap).mean())
                    scope = float(np.minimum(1.0, cap / F).mean())  # share of planned work delivered
                else:
                    seg = d / (m_hat * (1 + buffer)) * F
                    narrowed, scope = 0.0, float(np.minimum(1.0, 1 / (m_hat * (1 + buffer))).mean())
                done = np.concatenate([np.zeros((trials, 1)), np.cumsum(seg, axis=1)], axis=1)
                slip = done - months  # months late (negative = early) at each gate
                p_dec = float((slip[:, dec_idx] <= 1e-9).mean())
                p_end = float((slip[:, -1] <= 1e-9).mean())
                rows.append({"median": med, "sigma": sig, "policy": policy,
                             "p_decision": p_dec, "se_decision": math.sqrt(p_dec * (1 - p_dec) / trials),
                             "slip_decision": float(np.median(slip[:, dec_idx])),
                             "p_final": p_end, "slip_final": float(np.median(slip[:, -1])),
                             "narrowed": narrowed, "scope": scope, "mean_F": float(F.mean())})
    return rows


def render_simulation(cfg: dict, rows: list[dict], trials: int, seed: int, buffer: float, cap: float,
                      history: int = 5) -> str:
    dec = next(g for g in cfg["gates"] if g.get("kind") == "decision")
    head = (f"gate-slip simulation: trials={trials} seed={seed} segments={len(cfg['gates']) - 1} "
            f"decision={dec['id']} (month {dec['month']}) final={cfg['gates'][-1]['id']} (month {cfg['gates'][-1]['month']}) "
            f"buffer={buffer:.0%} cap={cap}x history={history}  [overrun model is an assumption]")
    out = [head,
           "median sigma mean_F policy  P(decision on time)  mc_se   median_slip_dec  P(final on time)  median_slip_final  narrowed_frac  scope"]
    for r in rows:
        out.append(f"{r['median']:>6.2f} {r['sigma']:>5.2f} {r['mean_F']:>6.3f} {r['policy']:<7} {r['p_decision']:>19.4f}  "
                   f"{r['se_decision']:.4f} {r['slip_decision']:>15.2f}  {r['p_final']:>16.4f}  {r['slip_final']:>17.2f}  {r['narrowed']:>13.3f}  {r['scope']:.3f}")
    return "\n".join(out)


def calibrate(path: Path) -> tuple[int, float, float]:
    """Your own overrun: each line holding two numbers is (planned, actual), in any one unit.

    Returns (n, median ratio, log-sd of the ratios). Lines with fewer than two numbers (headers,
    prose) are skipped, so a Markdown table `| task | planned | actual |` works as is.
    """
    ratios = []
    for line in path.read_text(encoding="utf-8").splitlines():
        nums = [float(x) for x in re.findall(r"(?<![\w.])\d+(?:\.\d+)?", line)]
        if len(nums) >= 2 and nums[0] > 0 and nums[1] > 0:
            ratios.append(nums[1] / nums[0])
    if len(ratios) < 3:
        raise SystemExit(f"{path}: need at least 3 (planned, actual) lines, found {len(ratios)}")
    logs = [math.log(r) for r in ratios]
    mu = sum(logs) / len(logs)
    sd = math.sqrt(sum((x - mu) ** 2 for x in logs) / (len(logs) - 1))
    return len(ratios), math.exp(mu), sd


# --------------------------------------------------------------------------- CLI
def resolve(root: Path, value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else root / p


def guard_out(parser: argparse.ArgumentParser, root: Path, out: Path) -> None:
    ref = (root / "runs").resolve()
    if out.resolve().is_relative_to(ref):
        parser.error(f"--out must not be under runs/ (author evidence); write your own plan "
                     "under work/phd/, or use --out - for stdout")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=DEFAULT_CONFIG, help=f"plan YAML/JSON (default {DEFAULT_CONFIG})")
    ap.add_argument("--out", default=DEFAULT_OUT, help=f"plan Markdown (default {DEFAULT_OUT}; '-' = stdout)")
    ap.add_argument("--root", default=str(ROOT), help="base directory for every relative path (default: repo root)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="report gate evidence; exit 1 if a due gate is unmet")
    mode.add_argument("--simulate", action="store_true", help="run the gate-slip experiment (the Do block)")
    mode.add_argument("--init", action="store_true", help="copy the templates into work/phd/ (no overwrite)")
    ap.add_argument("--gate", help="with --check: check only this gate id (exit 0 only if it is met)")
    ap.add_argument("--as-of", help="with --check: the date to judge 'due' against (default: today)")
    ap.add_argument("--trials", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--median", type=float, nargs="+", default=[1.0, 1.5],
                    help="median overrun factor(s) per segment (1.0 = median-one: the typical segment takes its "
                         "planned length; the mean factor is median*exp(sigma^2/2), so exp(-sigma^2/2) = mean-one)")
    ap.add_argument("--sigma", type=float, nargs="+", default=[0.2, 0.4], help="log-sd of the overrun factor")
    ap.add_argument("--buffer", type=float, default=0.2, help="slack fraction for the buffer policy")
    ap.add_argument("--cap", type=float, default=1.25, help="overrun cap for the narrow-at-gate policy")
    ap.add_argument("--history", type=int, default=5, help="past tasks used to calibrate the calib policy")
    ap.add_argument("--calibrate", help="with --simulate: file of (planned, actual) pairs; replaces --median/--sigma "
                    "with your measured median ratio and log-sd")
    a = ap.parse_args(argv)
    root = Path(a.root).resolve()

    if a.init:
        for tmpl, dest in INIT_FILES.items():
            target = root / dest
            if target.exists():
                print(f"exists, left unchanged: {dest}")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(TEMPLATES / tmpl, target)
            print(f"created {dest}")
        print("next: fill every placeholder in work/phd/self_phd.yaml and thesis_statement.md, then run with no flags")
        return 0

    config_path = resolve(root, a.config)
    if not config_path.is_file():
        ap.error(f"{a.config} not found; run --init first (it copies templates/self_phd.yaml there)")
    cfg = load_config(config_path)

    if a.check:
        as_of = dt.date.fromisoformat(a.as_of) if a.as_of else dt.date.today()
        lines, code = check(cfg, root, config_path, resolve(root, a.out if a.out != "-" else DEFAULT_OUT), as_of, a.gate)
        print("\n".join(lines))
        return code

    errs = validate(cfg)
    if errs:
        print("config: INVALID — fix these, then rerun:", file=sys.stderr)
        print("\n".join(f"  - {e}" for e in errs), file=sys.stderr)
        return 1

    if a.simulate:
        if a.calibrate:
            n, med, sd = calibrate(resolve(root, a.calibrate))
            print(f"calibration from {a.calibrate}: n={n} median_ratio={med:.3f} log_sd={sd:.3f}")
            a.median, a.sigma, a.history = [round(med, 3)], [round(sd, 3)], n
        rows = simulate(cfg, a.trials, a.median, a.sigma, a.buffer, a.cap, a.seed, a.history)
        print(render_simulation(cfg, rows, a.trials, a.seed, a.buffer, a.cap, a.history))
        return 0

    try:
        shown = config_path.relative_to(root)
    except ValueError:
        shown = config_path
    text = render_plan(cfg, str(shown), sha256_text(config_path))
    if a.out == "-":
        sys.stdout.write(text)
        return 0
    out = resolve(root, a.out)
    guard_out(ap, root, out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    b = compute_budget(cfg)
    print(f"wrote {out.relative_to(root) if out.is_relative_to(root) else out}: {len(cfg['gates'])} gates, "
          f"{len(cfg['projects'])} projects, {b['spark_hours']:.1f} local-machine hours, ${b['cloud_usd']:.0f} cloud")
    return 0


if __name__ == "__main__":
    sys.exit(main())
