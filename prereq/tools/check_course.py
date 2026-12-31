"""Check the delivered course inventory, local links, and Python example output.

This does not certify the planned curriculum or verify online destinations.
Only trusted course-authored Markdown code is executed. Each block gets a separate
isolated Python process and temporary working directory; this is execution
isolation for independence, not a security sandbox for untrusted code.
"""

import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
SECTIONS = ("Prerequisites", "Learning goals", "Mental model", "Speaking the language",
            "Translation practice", "Exercises", "Worked solutions", "Checkpoint")
DOCUMENT_FILES = ("README.md", "SOURCE.md", "TUTORIAL.md", "EXERCISES.md", "SOLUTIONS.md",
                  "PROTOCOL.md", "recreate.py", "test_recreate.py", "REPORT.md", "results.json")
EXCLUDED_PARTS = {".venv", ".uv-cache", "learner", ".git", ".codex", ".agents", ".aws"}
FENCE = re.compile(r"^```([^\n]*)\n(.*?)^```\s*$", re.MULTILINE | re.DOTALL)
LINK = re.compile(r"(?<!!)\[[^\]\n]+\]\(([^)\n]+)\)")


LESSON076_PATH = "lessons/08_deeper_linear_algebra/076_power_inverse_and_rayleigh_quotient_iteration.md"
LESSON076_SECTION_TITLES = {
    "Prerequisites": "Prerequisites and current scope",
    "Learning goals": "Learning goals and mental model",
    "Mental model": "Learning goals and mental model",
    "Worked solutions": "Full worked solutions",
}


def lesson_section_title(relative, section):
    """Only the accepted 076 identity has reviewed combined headings."""
    if relative == LESSON076_PATH:
        return LESSON076_SECTION_TITLES.get(section, section)
    return section


def lesson076_goal_model_parts(text):
    """Require distinct goal/model subheadings and substantive bodies in076."""
    headings = list(re.finditer(r"^## Learning goals and mental model\n", text,
                                re.MULTILINE))
    if len(headings) != 1:
        return (False, False)
    remainder = text[headings[0].end():]
    boundary = re.search(r"^#{1,2} [^\n]*(?:\n|\Z)", remainder, re.MULTILINE)
    body = remainder[:boundary.start()] if boundary else remainder
    parts = list(re.finditer(r"^### ([^\n]+)\n(.*?)(?=^### |\Z)", body,
                             re.MULTILINE | re.DOTALL))
    titles = [part.group(1) for part in parts]
    return tuple(titles.count(title) == 1
                 and len(next(part.group(2) for part in parts
                              if part.group(1) == title).split()) >= 40
                 for title in ("Learning goals", "Mental model"))


def mask_inline_code(text):
    """Mask matched backtick spans for the existing inline-link scan.

    Keep offsets/newlines and real link destinations intact. An unmatched run
    remains literal; backslashes escape openers, but not closers inside code.
    This is a link-scanning filter, not a replacement Markdown renderer.
    """
    masked = list(text)
    position = 0
    while position < len(text):
        # Once a non-code label closes, its destination is URL text, not code.
        if text.startswith("](", position):
            line_start = text.rfind("\n", 0, position) + 1
            label = "".join(masked[line_start:position + 1])
            end = text.find(")", position + 2)
            newline = text.find("\n", position + 2)
            if (re.search(r"\[[^\]\n]*\]$", label)
                    and end > position + 2
                    and (newline < 0 or end < newline)):
                position = end + 1
                continue
        if text.startswith("\\`", position):
            # Consume one escaped character, with paired backslashes literal.
            backslashes = 1
            previous = position - 1
            while previous >= 0 and text[previous] == "\\":
                backslashes += 1
                previous -= 1
            if backslashes % 2:
                position += 2
                continue
        if text[position] != "`":
            position += 1
            continue
        opener = re.match(r"`+", text[position:])
        width = len(opener.group())
        start = position
        position += width
        # Inline spans may cross soft line breaks, not a paragraph boundary.
        boundary = re.search(r"\n[ \t]*\n", text[position:])
        limit = position + boundary.start() if boundary else len(text)
        closer = next((run for run in re.finditer(r"`+", text[position:limit])
                       if len(run.group()) == width), None)
        if closer is None:
            continue
        end = position + closer.end()
        masked[start:end] = ["\n" if char == "\n" else " "
                             for char in text[start:end]]
        position = end
    return "".join(masked)


def included(path):
    return not any(part in EXCLUDED_PARTS for part in path.relative_to(ROOT).parts)


def unique_keys(pairs):
    """Reject duplicate JSON keys instead of silently replacing a fixture."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate fixture key: {key}")
        result[key] = value
    return result


def read_expected_outputs():
    fixtures = json.loads((ROOT / "verification/example_outputs.json").read_text(encoding="utf-8"),
                          object_pairs_hook=unique_keys)
    if not isinstance(fixtures, dict) or fixtures.get("schema_version") != 1:
        raise ValueError("Expected-output fixture schema_version must be 1")
    examples = fixtures.get("examples")
    if not isinstance(examples, dict):
        raise ValueError("Expected-output fixture examples must be a mapping")
    for relative, outputs in examples.items():
        if (not isinstance(outputs, list)
                or any(not isinstance(output, str) for output in outputs)):
            raise ValueError(f"Expected stdout entries must be a list of strings: {relative}")
    return examples


def publication_union(manifest, delivered_key, candidate_key, pattern):
    """Validate registered identities; candidates satisfy all existing gates."""
    delivered = manifest.get(delivered_key, [])
    candidates = manifest.get(candidate_key, [])
    for key, values in ((delivered_key, delivered), (candidate_key, candidates)):
        if (not isinstance(values, list)
                or any(not isinstance(p, str) or not re.fullmatch(pattern, p) for p in values)
                or len(values) != len(set(values))):
            raise ValueError(f"Invalid or duplicate identities in {key}")
    if set(delivered) & set(candidates):
        raise ValueError(f"Delivered and publication candidate identities overlap: {candidate_key}")
    return delivered + candidates


def document_role_paths(manifest):
    """Resolve every mandatory paper role without relocating accepted science."""
    directories = publication_union(manifest, "delivered_document_recreations",
                                    "publication_candidate_document_recreations",
                                    r"documents/[0-9][0-9]_[a-z0-9_]+")
    overrides = manifest.get("document_artifact_roles", {})
    if not isinstance(overrides, dict) or set(overrides) - set(directories):
        raise ValueError("Artifact-role mappings must name only registered documents")
    resolved = {}
    for directory in directories:
        roles = overrides.get(directory, {role: f"{directory}/{role}" for role in DOCUMENT_FILES})
        if not isinstance(roles, dict) or set(roles) != set(DOCUMENT_FILES):
            raise ValueError(f"{directory}: exactly all ten mandatory artifact roles are required")
        checked = {}
        for role in DOCUMENT_FILES:
            value = roles[role]
            if (not isinstance(value, str) or not value or Path(value).is_absolute()
                    or ".." in Path(value).parts or str(Path(value)) != value):
                raise ValueError(f"{directory}/{role}: normalized repository-relative path required")
            path = ROOT / value
            try:
                contained = path.resolve().is_relative_to(ROOT.resolve())
            except RuntimeError as error:
                raise ValueError(f"{directory}/{role}: invalid artifact resolution: {error}") from error
            if not contained:
                raise ValueError(f"{directory}/{role}: artifact resolves outside repository")
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f"{directory}/{role}: missing or empty artifact: {value}")
            checked[role] = value
        resolved[directory] = checked
    return resolved


def classical_ml_chapters(manifest):
    if "classical_ml_track" not in manifest:
        return []
    track = manifest["classical_ml_track"]
    expected = ["research/machine_learning/lessons/" + n + ".md" for n in (
        "ml01_supervised_tasks_risk_and_splits", "ml02_linear_regression_with_qr",
        "ml03_features_and_owned_preprocessing", "ml04_regularized_regression_and_capacity")]
    if (not isinstance(track, dict) or set(track) != {"status", "chapters", "project"}
            or not isinstance(track.get("status"), str)
            or track.get("status") not in {"publication_candidate", "delivered"}
            or track.get("chapters") != expected
            or track.get("project") != "research/machine_learning/projects/01_finite_regression"):
        raise ValueError("Invalid classical-ML track identity/status/project")
    for path in expected:
        if path not in manifest.get("required_stage_artifacts", []):
            raise ValueError("Classical-ML chapter is not registered: " + path)
    return expected


def main():
    try:
        manifest = json.loads((ROOT / "course_manifest.json").read_text(encoding="utf-8"),
                              object_pairs_hook=unique_keys)
        if not isinstance(manifest, dict):
            raise ValueError("Manifest must be an object")
        if "delivered_lessons" not in manifest:
            raise ValueError("Manifest requires delivered_lessons")
        registered_main = publication_union(manifest, "delivered_lessons",
                                            "publication_candidate_lessons",
                                            r"lessons/[0-9][0-9]_[a-z0-9_]+/[0-9][0-9][0-9]_[a-z0-9_]+\.md")
        numbers = [int(Path(p).name[:3]) for p in registered_main]
        if numbers != list(range(1, len(numbers) + 1)):
            raise ValueError("Registered main lesson IDs must be unique, ordered and contiguous from 001")
        document_roles = document_role_paths(manifest)
        registered_research = publication_union(manifest, "delivered_research_lessons",
                                               "publication_candidate_research_lessons",
                                               r"research/neural_networks/[0-9][0-9]_[a-z0-9_]+\.md")
        registered_classical_ml = classical_ml_chapters(manifest)
    except (OSError, UnicodeError, ValueError) as error:
        print(f"FAIL: manifest/document artifact roles: {error}")
        return 1
    errors = []
    delivered = registered_main
    research_lessons = registered_research
    document_directories = list(document_roles)
    if len(document_directories) != len(set(document_directories)):
        errors.append("Duplicate document recreation directories in manifest")
    if len(document_directories) > manifest["required_document_recreations"]:
        errors.append("More registered document recreations than the requested inventory")
    for relative in document_directories:
        if not re.fullmatch(r"documents/[0-9][0-9]_[a-z0-9_]+", relative):
            errors.append(f"Invalid document recreation directory: {relative}")
    document_tutorials = [document_roles[directory]["TUTORIAL.md"] for directory in document_directories]
    document_artifacts = [path for roles in document_roles.values() for path in roles.values()]
    all_lessons = delivered + research_lessons + document_tutorials
    example_references = manifest.get("example_references", [])
    example_sources = all_lessons + registered_classical_ml + example_references
    if len(delivered) != len(set(delivered)):
        errors.append("Duplicate delivered lesson paths in manifest")
    if len(example_sources) != len(set(example_sources)):
        errors.append("Duplicate Python example source paths in manifest")
    for relative in (example_sources + manifest["required_foundation_artifacts"]
                     + manifest.get("required_stage_artifacts", []) + document_artifacts):
        path = ROOT / relative
        if not path.is_file() or path.stat().st_size == 0:
            errors.append(f"Missing or empty required file: {relative}")
    discovered = {str(path.relative_to(ROOT)) for path in (ROOT / "lessons").rglob("*.md")
                  if included(path)}
    if discovered != set(delivered):
        errors.append("Manifest and actual lesson files differ: " + str(discovered ^ set(delivered)))
    discovered_research = {str(path.relative_to(ROOT))
                           for path in (ROOT / "research").rglob("[0-9][0-9]_*.md")
                           if included(path)}
    if discovered_research != set(research_lessons):
        errors.append("Manifest and research lessons differ: "
                      + str(discovered_research ^ set(research_lessons)))
    discovered_classical_ml = {str(path.relative_to(ROOT))
                               for path in (ROOT / "research/machine_learning/lessons").glob("ml[0-9][0-9]_*.md")
                               if included(path)}
    if discovered_classical_ml != set(registered_classical_ml):
        errors.append("Manifest and classical-ML chapters differ: "
                      + str(discovered_classical_ml ^ set(registered_classical_ml)))
    discovered_documents = {str(path.relative_to(ROOT))
                            for path in (ROOT / "documents").glob("[0-9][0-9]_*")
                            if path.is_dir() and included(path)}
    if discovered_documents != set(document_directories):
        errors.append("Manifest and document recreation folders differ: "
                      + str(discovered_documents ^ set(document_directories)))

    link_count = 0
    markdown_files = []
    python_examples = {}
    for path in ROOT.rglob("*.md"):
        relative = path.relative_to(ROOT)
        if not included(path):
            continue
        markdown_files.append(path)
        text = path.read_text(encoding="utf-8")
        blocks = [block.group(2) for block in FENCE.finditer(text)
                  if block.group(1).strip() == "python"]
        if blocks:
            python_examples[str(relative)] = blocks
        if str(relative) in all_lessons:
            for section in SECTIONS:
                title = lesson_section_title(str(relative), section)
                missing = (re.search(r"^## " + re.escape(title) + r"\n", text,
                                     re.MULTILINE) is None
                           if str(relative) == LESSON076_PATH
                           else f"## {section}\n" not in text)
                if missing:
                    errors.append(f"Missing section {section!r} in {relative}")
            if str(relative) == LESSON076_PATH:
                complete = lesson076_goal_model_parts(text)
                for section, present in zip(("Learning goals", "Mental model"), complete):
                    if not present:
                        errors.append(f"Missing substantive nested {section!r} body in {relative}")
        content = mask_inline_code(FENCE.sub("", text))
        for match in LINK.finditer(content):
            target = match.group(1).strip().strip("<>")
            split = urlsplit(target)
            if split.scheme or split.netloc or not split.path:
                continue
            link_count += 1
            destination = path.parent / unquote(split.path)
            if not destination.exists():
                errors.append(f"Broken local link in {relative}: {target}")

    unlisted = set(python_examples) - set(example_sources)
    if unlisted:
        errors.append("Python examples in sources missing from manifest: " + str(sorted(unlisted)))
    try:
        expected_outputs = read_expected_outputs()
    except (OSError, ValueError) as error:
        errors.append(f"Cannot read expected-output fixtures: {error}")
        expected_outputs = {}
    for relative in sorted(set(expected_outputs) - set(python_examples)):
        errors.append(f"Extra expected-output fixture source: {relative}")
    for relative, blocks in python_examples.items():
        if relative not in expected_outputs:
            errors.append(f"Missing expected-output fixtures: {relative}")
            continue
        expected_count = len(expected_outputs[relative])
        if expected_count != len(blocks):
            difference = "Missing" if expected_count < len(blocks) else "Extra"
            errors.append(f"{difference} expected-output fixture entries in {relative}: "
                          f"{len(blocks)} Python blocks, {expected_count} stdout entries")

    block_count = 0
    for relative, blocks in python_examples.items():
        if (relative not in example_sources or relative not in expected_outputs
                or len(expected_outputs[relative]) != len(blocks)):
            continue  # Diagnostics above remain; incomplete sources must not run.
        outputs = expected_outputs[relative]
        for index, code in enumerate(blocks):
            with tempfile.TemporaryDirectory(prefix="math-course-check-") as working:
                block_count += 1
                label = f"{relative}, Python block {index + 1}"
                try:
                    result = subprocess.run([sys.executable, "-I", "-c", code],
                                            cwd=working, text=True, capture_output=True,
                                            timeout=10, check=False)
                except subprocess.TimeoutExpired:
                    errors.append(f"Python example timed out in {label}")
                    continue
                if result.returncode:
                    errors.append(f"Python example failed in {label}: {result.stderr.strip()}")
                elif index < len(outputs) and result.stdout != outputs[index]:
                    errors.append(f"Python example stdout mismatch in {label}: "
                                  f"expected {outputs[index]!r}, got {result.stdout!r}")

    python_count = 0
    for path in ROOT.rglob("*.py"):
        relative = path.relative_to(ROOT)
        if not included(path):
            continue
        python_count += 1
        try:
            compile(path.read_text(encoding="utf-8"), str(relative), "exec")
        except SyntaxError as error:
            errors.append(f"Python syntax error in {relative}: {error}")

    if manifest.get("publication_candidate_lessons"):
        print(f"Main publication counts: {len(manifest.get('delivered_lessons', []))} delivered lessons, "
              f"{len(manifest['publication_candidate_lessons'])} candidate lessons.")
    if manifest.get("publication_candidate_research_lessons") or manifest.get("publication_candidate_document_recreations"):
        print(f"Publication counts: {len(manifest.get('delivered_research_lessons', []))} delivered research, "
              f"{len(manifest.get('publication_candidate_research_lessons', []))} candidate research; "
              f"{len(manifest.get('delivered_document_recreations', []))} delivered papers, "
              f"{len(manifest.get('publication_candidate_document_recreations', []))} candidate papers.")
    if "classical_ml_track" in manifest:
        candidate = manifest["classical_ml_track"]["status"] == "publication_candidate"
        print(f"Classical ML counts: {0 if candidate else len(registered_classical_ml)} delivered chapters, "
              f"{len(registered_classical_ml) if candidate else 0} candidate chapters (separate from main/NN).")
    print(f"Checked {len(delivered)} main lessons, {len(research_lessons)} research lessons, "
          f"{len(document_directories)} document recreation inventories, "
          f"{len(markdown_files)} Markdown files,")
    print(f"{link_count} local links, {block_count} independent Python examples, "
          f"and syntax of {python_count} Python files.")
    if errors:
        for error in errors:
            print("FAIL:", error)
        return 1
    print("Delivered-file and expected stdout checks passed. "
          "Experiment claims require their separate tests and reviewed reports; "
          "planned stages remain unverified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
