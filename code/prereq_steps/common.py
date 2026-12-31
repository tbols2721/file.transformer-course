"""common.py -- command-line entry for the checker of the prereq step-by-step layer.

    python code/prereq_steps/common.py prereq/lessons/05_calculus/039_derivatives_as_local_linear_maps.md
    python code/prereq_steps/common.py            # every lesson that carries the marker line

The checker's code is in pq_checks.py in this folder: read that file. This one only starts it. It is
never imported as a module, because another folder under code/ has its own module called `common`,
and two modules cannot share one name inside one test run.
"""
import importlib.util
import sys
from pathlib import Path


def load_checks():
    """Load pq_checks.py from this folder under its own name."""
    if "pq_checks" in sys.modules:
        return sys.modules["pq_checks"]
    path = Path(__file__).resolve().with_name("pq_checks.py")
    spec = importlib.util.spec_from_file_location("pq_checks", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["pq_checks"] = module
    spec.loader.exec_module(module)
    return module


if __name__ == "__main__":
    raise SystemExit(load_checks().main(sys.argv[1:]))
