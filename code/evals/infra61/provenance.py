"""Record local package versions and hashes of cached model files, offline."""

import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform

from huggingface_hub import scan_cache_dir


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


if __name__ == "__main__":
    import argparse

    root = Path(__file__).resolve().parents[3]
    ap = argparse.ArgumentParser()
    # Default: your evidence directory; --out runs/61/evidence reproduces the reference.
    ap.add_argument("--out", type=Path, default=root / "work/chapters/ch61/evidence")
    out = ap.parse_args().out
    if out.resolve().is_relative_to(root / "runs"):
        ap.error("--out must not be under runs/ (author evidence)")
    out.mkdir(parents=True, exist_ok=True)
    versions = sorted(
        f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions()
    )
    (out / "environment-freeze.txt").write_text("\n".join(versions) + "\n")
    models = []
    for repo in scan_cache_dir().repos:
        if repo.repo_id not in ("gpt2", "Qwen/Qwen3-0.6B"):
            continue
        for revision in repo.revisions:
            files = {
                f.file_name: {"sha256": file_hash(f.file_path), "bytes": f.size_on_disk}
                for f in revision.files
            }
            models.append(
                {
                    "model": repo.repo_id,
                    "revision": revision.commit_hash,
                    "files": files,
                }
            )
    record = {
        "machine": platform.machine(),
        "models": models,
        "source_hashes": {
            str(p): file_hash(p)
            for p in sorted(Path("code/evals/infra61").glob("*.py"))
        },
    }
    (out / "provenance.json").write_text(json.dumps(record, indent=2) + "\n")
    print(
        json.dumps(
            {
                "models": [
                    {
                        "model": r["model"],
                        "revision": r["revision"],
                        "files": len(r["files"]),
                    }
                    for r in models
                ],
                "package_versions": len(versions),
            },
            sort_keys=True,
        )
    )
