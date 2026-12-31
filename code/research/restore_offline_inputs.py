"""Check or recover pinned ignored inputs from an explicitly selected local checkout.

No downloading, training, unpickling, source discovery, or existing-file replacement.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import tempfile

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = Path(__file__).with_name("fixtures") / "offline_inputs.json"


def relative_path(value):
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError("Input paths must be nonempty relative POSIX paths")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or str(path) != value:
        raise ValueError(f"Unsafe or noncanonical input path: {value!r}")
    if not (value.startswith("paper/") and value.endswith(".pdf") or
            value.startswith(("runs/47/", "runs/48/")) and value.endswith("/last.pt")):
        raise ValueError(f"Path is outside the supported ignored-input groups: {value}")
    return path


def load_manifest(path):
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict) or type(data.get("schema_version")) is not int or data["schema_version"] != 1:
        raise ValueError("Unsupported input manifest schema")
    entries = data.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Manifest entries must be a nonempty list")
    seen = set()
    for row in entries:
        if not isinstance(row, dict):
            raise ValueError("Manifest entries must be objects")
        relative_path(row.get("path"))
        if row["path"] in seen:
            raise ValueError(f"Duplicate input: {row['path']}")
        seen.add(row["path"])
        if type(row.get("bytes")) is not int or row["bytes"] <= 0:
            raise ValueError("Each input requires a positive integer byte count")
        if not isinstance(row.get("sha256"), str) or not re.fullmatch(r"[a-f0-9]{64}", row["sha256"]):
            raise ValueError("Each input requires a lowercase SHA-256 digest")
    return entries


def confined_path(root, relative):
    root = Path(root)
    if root.is_symlink():
        raise ValueError(f"Root must not be a symlink: {root}")
    root = root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"Root is not a directory: {root}")
    relative = relative_path(relative)
    path = root
    for part in relative.parts:
        path = path / part
        if path.is_symlink():
            raise ValueError(f"Symlink input component refused: {path}")
    return path


def matches(path, row):
    if not path.is_file() or path.stat().st_size != row["bytes"]:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest() == row["sha256"]


def copy_verified(source, target, row):
    """Verify the bytes actually copied, then publish without replacing a winner."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".offline-input-", delete=False) as stream:
            temporary = Path(stream.name)
            with source.open("rb") as original:
                for block in iter(lambda: original.read(1024 * 1024), b""):
                    stream.write(block)
            stream.flush()
            os.fsync(stream.fileno())
        if not matches(temporary, row):
            raise ValueError("Source changed or copied bytes differ from the recovery pin")
        # Same-directory hard link is atomic and fails if target already exists.
        os.link(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def recover(root, source_root, entries, *, restore=False):
    if restore and source_root is None:
        raise ValueError("Restoration requires an explicit local source root")
    results = []
    for row in entries:
        result = {"path": row["path"], "sha256": row["sha256"], "bytes": row["bytes"]}
        try:
            target = confined_path(root, row["path"])
            if target.exists():
                result["status"] = "present" if matches(target, row) else "existing-differs"
            elif source_root is None:
                result["status"] = "missing"
            else:
                source = confined_path(source_root, row["path"])
                if not source.exists():
                    result["status"] = "source-missing"
                elif not matches(source, row):
                    result["status"] = "source-differs"
                elif restore:
                    copy_verified(source, target, row)
                    result["status"] = "restored"
                else:
                    result["status"] = "available-locally"
        except (OSError, ValueError) as error:
            result.update(status="error", reason=str(error))
        results.append(result)
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, help="existing local file.transformer directory; never searched automatically")
    parser.add_argument("--restore", action="store_true", help="copy missing exact-byte inputs; preserve every existing target")
    parser.add_argument("--json", action="store_true", help="emit the verification receipt as JSON")
    args = parser.parse_args(argv)
    if args.restore and args.source_root is None:
        parser.error("--restore requires --source-root")
    results = recover(ROOT, args.source_root, load_manifest(MANIFEST), restore=args.restore)
    ready = all(row["status"] in {"present", "restored"} for row in results)
    receipt = {"schema_version": 1, "restore_requested": args.restore, "all_present": ready, "inputs": results}
    if args.json:
        print(json.dumps(receipt, indent=2))
    else:
        for row in results:
            print(f"{row['status']}: {row['path']}" + (f" ({row['reason']})" if "reason" in row else ""))
        print("All pinned inputs present." if ready else "Some pinned inputs remain absent or different; existing files were preserved.")
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
