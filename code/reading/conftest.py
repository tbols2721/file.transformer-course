import sys, pathlib
# make `lab_gpt` (code/lab_gpt) and the chapter scripts importable when pytest runs from the repo root
_code = pathlib.Path(__file__).resolve().parents[1]
for p in (str(_code), str(_code / "reading")):
    if p not in sys.path:
        sys.path.insert(0, p)
