"""
nbhelpers.py -- small helpers shared by the companion notebooks.

The notebooks never copy code from `code/`; they import it. Two things make
that awkward and are solved here:

1. Several scripts have names that start with a digit (`09_transformer_numpy_backprop.py`),
   which `import` cannot spell. `load_module()` imports them by file name.
2. `11_linear_algebra_lora.py` runs all of its experiments at module level, so
   importing it would take minutes and download GPT-2. `load_defs()` reads the
   file, keeps only the named top-level definitions, and executes just those.
   The code still comes from the file in `code/`; nothing is copied.

`device()` picks the GPU when there is one (the reader's DGX Spark) and
`scaled()` lets a notebook grow a training run automatically on a GPU.
"""

import ast
import importlib.util
import sys
from pathlib import Path

CODE = (Path(__file__).resolve().parent.parent / "code")
LAB_GPT = CODE / "lab_gpt"
LAB_SOLUTION = CODE / "lab_solution"
PAPER_TXT = CODE.parent / "paper" / "attention_is_all_you_need.txt"

for p in (CODE, LAB_GPT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def load_module(filename, name=None):
    """Import `code/<filename>` even if its name starts with a digit.
    Example: bp = load_module("09_transformer_numpy_backprop.py")."""
    path = CODE / filename
    name = name or path.stem.lstrip("0123456789_")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_defs(filename, names, namespace):
    """Execute only the named top-level `def` / `class` / assignments of
    `code/<filename>` (or any path relative to code/) inside `namespace`,
    in source order. Returns the namespace.

    Use this for scripts that do heavy work at import time; pre-populate
    `namespace` with the imports those definitions rely on."""
    path = CODE / filename
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    wanted = set(names)

    def assigned(node):
        out = set()
        for t in node.targets:
            if isinstance(t, ast.Name):
                out.add(t.id)
            elif isinstance(t, ast.Tuple):
                out |= {e.id for e in t.elts if isinstance(e, ast.Name)}
        return out

    picked, found = [], set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in wanted:
            picked.append(node)
            found.add(node.name)
        elif isinstance(node, ast.Assign) and wanted & assigned(node):
            picked.append(node)
            found |= assigned(node)
    missing = wanted - found
    if missing:
        raise NameError(f"{filename}: definitions not found: {sorted(missing)}")
    module = ast.Module(body=picked, type_ignores=[])
    exec(compile(module, str(path), "exec"), namespace)
    return namespace


def device():
    """'cuda' on the DGX Spark (or any CUDA machine), else 'cpu'."""
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def scaled(cpu_value, gpu_value, what="steps"):
    """Return cpu_value on CPU and gpu_value on a GPU, and say which was used."""
    dev = device()
    value = gpu_value if dev == "cuda" else cpu_value
    print(f"device = {dev}: using {value} {what}"
          + (f" (CPU setting would be {cpu_value})" if dev == "cuda" else
             f" (a GPU would use {gpu_value})"))
    return value


def hf_local_first(loader, name, **kwargs):
    """Call `loader.from_pretrained(name, ...)` from the local Hugging Face cache
    first (no network); fall back to a download if it is not cached."""
    try:
        return loader.from_pretrained(name, local_files_only=True, **kwargs)
    except Exception:  # noqa: BLE001  (not cached, or a different cache layout)
        return loader.from_pretrained(name, **kwargs)
