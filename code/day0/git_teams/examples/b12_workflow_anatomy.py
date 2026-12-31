import yaml
import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root

WORKFLOW = """\
name: tests
on:
  pull_request:
    branches: [main]
  push:
    branches: [main]
permissions:
  contents: read
jobs:
  test:
    runs-on: ubuntu-latest
    timeout-minutes: 15
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.13"
      - run: python -m pip install -r requirements.txt
      - run: python -m pytest -q
"""
doc = yaml.safe_load(WORKFLOW)
print("top-level keys as PyYAML sees them:", list(doc))
print("note: YAML 1.1 reads the bare key `on` as the boolean", repr(list(doc)[1]))
triggers = doc[True]
print("events that start the workflow     :", list(triggers))
job = doc["jobs"]["test"]
print("job 'test' runs on                 :", job["runs-on"])
print("token permissions                  :", doc["permissions"])
for n, step in enumerate(job["steps"], 1):
    print(f"step {n}: {'uses ' + step['uses'] if 'uses' in step else 'run  ' + step['run']}")
