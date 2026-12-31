"""Execute the small Chapter 6 notebook in a fresh CPU-only kernel."""

import argparse
import os
from pathlib import Path
import sys

import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "4"
    path = Path("notebooks/nb06_attention_by_hand.ipynb")
    notebook = nbformat.read(path, as_version=4)
    km = KernelManager(kernel_name="python3")
    km.kernel_spec.argv = [
        sys.executable,
        "-m",
        "ipykernel_launcher",
        "-f",
        "{connection_file}",
    ]
    client = NotebookClient(
        notebook,
        timeout=120,
        km=km,
        resources={"metadata": {"path": str(path.parent.resolve())}},
    )
    client.execute()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, args.out)
    print(
        f"PASS {path}: {sum(c.cell_type == 'code' for c in notebook.cells)} code cells executed"
    )
