"""Behavior, transfer calculations, executable prose, and reader compatibility."""
import ast
import hashlib
import json
import re
import runpy
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).parent
PYTHON = runpy.run_path(str(HERE / "04_python_execution.py"))
MODEL = runpy.run_path(str(HERE / "04_model_calls.py"))
BRIDGE = ROOT / "tutorial/00_cs_foundations_python_model_calls.md"


@pytest.mark.parametrize("x,factor,answer", [(4, 10, 40), (-1, 3, -3), (-2, 2, -4), (0, 5, 0)])
def test_function_argument_and_return(x, factor, answer):
    assert PYTHON["scale"](x, factor) == answer
    assert PYTHON["scale"](3) == 6


@pytest.mark.parametrize("initial", [[1, 2], []])
def test_mutation_then_local_rebinding(initial):
    caller = initial.copy()
    result = PYTHON["append_then_rebind"](caller)
    assert caller == initial + [9]
    assert result == [0] and result is not caller


def test_persistent_receiver_and_local_names():
    Counter = PYTHON["Counter"]
    first, second = Counter(10), Counter(-4)
    result = first.add(-3)
    assert result == 7
    assert Counter.add(first, 2) == 9
    assert result == 7 and first.value == 9
    assert second.add(5) == 1
    assert not hasattr(first, "updated")
    assert first.__dict__ == {"value": 9}


def fixed_model():
    torch.manual_seed(0)
    model = MODEL["TinyNet"](hidden=2)
    MODEL["set_example_weights"](model)
    return model


def test_constructor_does_not_run_forward_and_transfer_intermediates(monkeypatch):
    TinyNet = MODEL["TinyNet"]
    original = TinyNet.forward
    calls = []

    def observed_forward(self, x):
        calls.append((self, x))
        return original(self, x)

    monkeypatch.setattr(TinyNet, "forward", observed_forward)
    model = fixed_model()
    assert calls == []
    X = torch.tensor([[-1., 2.], [0., 0.], [3., -2.]])  # (B=3, 2)
    with torch.no_grad():
        preactivation = model.layer1(X)  # (B=3, 2)
        assert torch.equal(preactivation, torch.tensor([[3., 2.], [0., -1.], [-1., -6.]]))
        assert torch.equal(torch.relu(preactivation), torch.tensor([[3., 2.], [0., 0.], [0., 0.]]))
        model(X)  # (B=3, 2)
    assert len(calls) == 1 and calls[0][0] is model and calls[0][1] is X


@pytest.mark.parametrize("rows,expected", [
    ([[0., 1.], [1., 0.]], [[3., 4.], [2., 2.]]),
    ([[2., 2.]], [[7., 12.]]),
    ([[-1., 2.], [0., 0.], [3., -2.]], [[2., 8.], [1., 0.], [1., 0.]]),
    ([[0., 3.]], [[5., 14.]]),  # unseen changed input; both hidden units active
])
def test_model_arithmetic_persistence_and_input_ownership(rows, expected):
    model = fixed_model()
    X = torch.tensor(rows)  # (B, 2)
    input_before = X.clone()  # (B, 2)
    state_before = MODEL["snapshot"](model)
    parameters = tuple(model.parameters())
    layers = model.layer1, model.layer2
    with torch.no_grad():
        output = model(X)  # (B, 2)
        repeated = model(X)  # (B, 2)
    assert torch.equal(output, torch.tensor(expected))
    assert torch.equal(output, repeated)
    assert torch.equal(X, input_before)
    assert model.layer1 is layers[0] and model.layer2 is layers[1]
    assert all(now is then for now, then in zip(model.parameters(), parameters))
    assert all(torch.equal(state_before[k], v) for k, v in model.state_dict().items())
    assert not hasattr(model, "h")


def test_inherited_call_hooks_and_receiver_binding():
    model = fixed_model()
    events = []
    seen_inputs = []
    handles = []
    for label, module in [("model", model), ("layer1", model.layer1), ("layer2", model.layer2)]:
        def enter(receiver, args, label=label, module=module):
            assert receiver is module
            events.append("enter " + label)
            if label == "model":
                seen_inputs.append(args[0])

        def leave(receiver, args, output, label=label, module=module):
            assert receiver is module
            events.append("leave " + label)

        handles.extend([module.register_forward_pre_hook(enter), module.register_forward_hook(leave)])
    X = torch.tensor([[0., 1.]])  # (B=1, 2)
    try:
        with torch.no_grad():
            model(X)  # (B=1, 2)
    finally:
        for handle in handles:
            handle.remove()
    assert seen_inputs[0] is X
    assert events == ["enter model", "enter layer1", "leave layer1",
                      "enter layer2", "leave layer2", "leave model"]
    assert "__call__" not in MODEL["TinyNet"].__dict__


def test_state_dictionary_shares_storage_but_does_not_save(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = fixed_model()
    state = model.state_dict()
    before = MODEL["snapshot"](model)
    assert list(state) == ["layer1.weight", "layer1.bias", "layer2.weight", "layer2.bias"]
    assert state["layer2.bias"].data_ptr() == model.layer2.bias.data_ptr()
    X = torch.tensor([[-1., 2.], [0., 0.], [3., -2.]])  # (B=3, 2)
    with torch.no_grad():
        baseline = model(X)  # (B=3, 2)
        model.layer2.bias.add_(torch.tensor([2., -1.]))  # (2,)
        changed = model(X)  # (B=3, 2)
    assert torch.equal(before["layer2.bias"], torch.tensor([1., 0.]))
    assert torch.equal(state["layer2.bias"], torch.tensor([3., -1.]))
    assert torch.equal(changed, baseline + torch.tensor([2., -1.]))
    assert torch.equal(changed, torch.tensor([[4., 7.], [3., -1.], [3., -1.]]))
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("hidden", [2, 3, 8])
def test_construction_shapes_and_feature_contract(hidden):
    model = MODEL["TinyNet"]() if hidden == 8 else MODEL["TinyNet"](hidden)
    assert [tuple(p.shape) for p in model.parameters()] == [(hidden, 2), (hidden,), (2, hidden), (2,)]
    assert not hasattr(model, "hidden")
    with torch.no_grad():
        assert tuple(model(torch.zeros(3, 2)).shape) == (3, 2)
        assert tuple(model(torch.zeros(1, 2)).shape) == (1, 2)
        with pytest.raises(RuntimeError, match="shapes cannot be multiplied"):
            model(torch.zeros(1, 3))


def test_all_documented_examples_and_solution_outputs(tmp_path):
    text = BRIDGE.read_text()
    snippets = re.findall(r"^```python\n(.*?)^```", text, re.M | re.S)
    expected = ["caller: 3 40\ndefault: 6\n", "caller list: [1, 2, 9]\nreturned list: [0]\nsame object: False\n",
                "returns: 8 6\nstored: 6 100\nlocal stored: False\n", "logits: [[3.0, 4.0], [2.0, 2.0]]\n"]
    assert len(snippets) == len(expected)  # explicit executable-example contract, not a teaching quota
    for i, (snippet, output) in enumerate(zip(snippets, expected)):
        path = tmp_path / f"example_{i}.py"
        path.write_text(snippet)
        result = subprocess.run([sys.executable, str(path)], capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, result.stderr
        assert result.stdout == output
        assert output.rstrip() in text
    for source, modes in [("04_python_execution.py", ["function", "alias", "counter", "solutions"]),
                          ("04_model_calls.py", ["trace", "solutions"])]:
        for mode in modes:
            result = subprocess.run([sys.executable, str(HERE / source), mode],
                                    capture_output=True, text=True, timeout=30)
            assert result.returncode == 0, result.stderr
            assert result.stdout.rstrip() in text
    # The textbook and executable use precisely the same TinyNet definition.
    def definition(source):
        return ast.dump(next(node for node in ast.parse(source).body
                             if isinstance(node, ast.ClassDef) and node.name == "TinyNet"))
    assert definition(snippets[-1]) == definition((HERE / "04_model_calls.py").read_text())


def test_imports_do_not_train_or_print():
    for source in ["04_python_execution.py", "04_model_calls.py"]:
        result = subprocess.run([sys.executable, "-c",
                                 "import runpy; runpy.run_path(" + repr(str(HERE / source)) + ")"],
                                capture_output=True, text=True, timeout=30)
        assert result.returncode == 0 and result.stdout == "", result.stderr


def test_chapter_outline_head_layout_and_terminal_catalogue():
    fixture = json.loads((HERE / "fixtures/python_model_calls_preservation.json").read_text())
    chapter = (ROOT / "tutorial/04_coding_from_zero.md").read_text()
    headings = re.findall(r"^#{2,3} .+$", chapter, re.M)
    assert headings == fixture["chapter4_headings"]
    layout = chapter.split("### Reshape and transpose: rearranging without changing data\n", 1)[1].split("### Masks\n", 1)[0]
    assert hashlib.sha256(layout.encode()).hexdigest() == fixture["head_layout_sha256"]
    sys.path.insert(0, str(HERE / "research"))
    try:
        lesson = runpy.run_path(str(HERE / "research/lesson.py"))
        catalogue = lesson["catalogue"](ROOT)
        assert catalogue["day0/cs_foundations_python_model_calls"] == BRIDGE.resolve()
        assert catalogue["ch04"] == ROOT / "tutorial/04_coding_from_zero.md"
        sections = lesson["split_sections"](BRIDGE.read_text())
        blocks = [block for section in sections for block in lesson["run_blocks"](section.text)]
        assert any("04_python_execution.py function" in b.command for b in blocks)
        assert any("04_model_calls.py trace" in b.command for b in blocks)
    finally:
        sys.path.pop(0)
