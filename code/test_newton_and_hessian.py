"""Numerical claims and published transcript for Chapter 18.12."""

import importlib.util
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "code/12b_newton_and_hessian.py"
SPEC = importlib.util.spec_from_file_location("newton_hessian", SCRIPT)
newton = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(newton)


@pytest.mark.parametrize("start", [(-9.0, 1.0), (2.0, -3.0), (0.0, 0.0)])
def test_one_step_reaches_quadratic_minimum(start):
    hessian = np.diag([1.0, 100.0])
    point = np.array(start)
    step = newton.newton_step(hessian, hessian @ point)
    assert np.linalg.norm(point + step) <= 1e-12


def test_newton_also_solves_rotated_shifted_quadratic():
    """Prevent an implementation that only knows the diagonal bowl or zero minimum."""
    hessian = np.array([[50.5, -49.5], [-49.5, 50.5]])
    minimum = np.array([2.0, -3.0])
    start = np.array([-9.0, 1.0])
    gradient = hessian @ (start - minimum)
    step = newton.newton_step(hessian, gradient)
    assert np.linalg.norm(start + step - minimum) <= 1e-12


def test_gd_counts_follow_condition_number_and_stopping_rule():
    result = newton.quadratic_demo()
    assert result["steps"] == 240
    assert result["before"] > 0.01 >= result["after"]
    assert [row[3] for row in result["sweep"]] == [1, 23, 231, 2303]
    for condition, rate, contraction, count, predicted in result["sweep"]:
        assert count == predicted
        assert contraction**count <= 0.01 < contraction**(count - 1)
        assert max(abs(1 - rate), abs(1 - rate * condition)) == pytest.approx(contraction)


def test_squared_gradient_scaling_leaves_rotated_bowl_ill_conditioned():
    result = newton.preconditioner_demo()
    assert result["hessian"][0, 1] != 0
    np.testing.assert_allclose(result["eigenvalues"], [1.0, 100.0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(result["corrected"], [1.0, 1.0], rtol=0, atol=1e-12)
    for key in ("condition", "scaled_condition", "jacobi_condition"):
        assert result[key] == pytest.approx(100.0, abs=1e-10)
    np.testing.assert_allclose(result["whitened"], np.eye(2), rtol=0, atol=1e-12)
    # Independently check the claimed first-step moment using PyTorch's optimizer.
    theta = torch.ones(2, dtype=torch.float64, requires_grad=True)  # (2,)
    hessian = torch.tensor(result["hessian"], dtype=torch.float64)  # (2, 2)
    optimizer = torch.optim.Adam([theta], betas=(0.9, 0.98), eps=1e-9)
    (0.5 * theta @ hessian @ theta).backward()  # ()
    optimizer.step()
    moment = optimizer.state[theta]["exp_avg_sq"] / (1.0 - 0.98)  # (2,)
    torch.testing.assert_close(moment, torch.ones_like(moment), rtol=0, atol=1e-12)


def test_newton_moves_to_saddle_and_can_raise_loss():
    result = newton.saddle_demo()
    assert np.linalg.norm(result["final"]) <= 1e-12
    assert np.dot(result["gradient"], result["step"]) > 0
    loss = lambda point: newton.quadratic_loss(result["hessian"], point)
    assert loss(result["start"]) == -3.0
    assert loss(result["final"]) == 0.0
    assert loss(result["gd"]) == pytest.approx(-5.12)
    assert loss(result["damped"]) == pytest.approx(-35.64)
    assert np.dot(result["gradient"], result["damped_step"]) < 0
    # A gradient-based damped step cannot leave an exact stationary point.
    np.testing.assert_array_equal(newton.newton_step(result["hessian"], np.zeros(2), 3), [0, 0])


def test_positive_curvature_does_not_guarantee_safe_full_step():
    result = newton.overshoot_demo()
    assert result["hessian"] > 0
    assert result["gradient"] * result["step"] < 0  # downhill direction, too long
    assert result["step"] == pytest.approx(4.8)
    assert newton.quartic_loss(result["final"]) == pytest.approx(197.9964)
    assert newton.quartic_loss(result["damped"]) == pytest.approx(-0.240975)
    assert newton.quartic_loss(result["damped"]) < newton.quartic_loss(result["start"])


def test_damping_limits_and_singular_boundary():
    hessian = np.diag([1.0, 100.0])
    gradient = np.array([-9.0, 100.0])
    exact = newton.newton_step(hessian, gradient)
    np.testing.assert_allclose(newton.newton_step(hessian, gradient, 1e-9), exact, atol=1e-8, rtol=0)
    strong = 1e8
    scaled_step = strong * newton.newton_step(hessian, gradient, strong)
    np.testing.assert_allclose(scaled_step, -gradient, atol=1e-4, rtol=0)
    with pytest.raises(np.linalg.LinAlgError):
        newton.newton_step(np.diag([2.0, -2.0]), gradient, damping=2.0)


def test_small_transformer_storage_count():
    result = newton.storage_demo()
    assert (result["decayed"], result["other"], result["parameters"]) == (229376, 4928, 234304)
    assert result["entries"] == 54898364416
    assert result["bytes_per_entry"] == 4
    assert result["bytes"] == 219593457664
    assert result["gib"] == pytest.approx(204.51234436035156)
    assert result["leading_cholesky_flops"] == pytest.approx(234304**3 / 3)


@pytest.mark.parametrize("point", [(0.2, -0.3), (0.0, 0.0), (0.7, 0.1)])
@pytest.mark.parametrize("direction", [(0.6, -0.8), (1.0, 0.0)])
@pytest.mark.parametrize("delta", [1e-5, 3e-5])
def test_hvp_matches_central_gradient_difference(point, direction, delta):
    theta = torch.tensor(point, dtype=torch.float64)  # (2,)
    vector = torch.tensor(direction, dtype=torch.float64)  # (2,)
    actual = newton.hvp(newton.tiny_loss, theta, vector)  # (2,)
    difference = newton.finite_difference_hvp(newton.tiny_loss, theta, vector, delta)  # (2,)
    assert float((actual - difference).abs().max()) <= 1e-7


def test_hvp_against_hand_derived_neuron_hessian():
    """A separate analytic oracle verifies the loss, penalty and product orientation."""
    theta = np.array([0.2, -0.3])
    design = np.column_stack([[-1.0, 0.0, 1.0, 2.0], np.ones(4)])
    target = np.array([-0.5, 0.0, 0.5, 1.0])
    prediction = np.tanh(design @ theta)
    first = 1.0 - prediction**2
    second = -2.0 * prediction * first
    curvature = first**2 + (prediction - target) * second
    hessian = design.T @ (curvature[:, None] * design) / len(target) + 0.1 * np.eye(2)
    expected = hessian @ np.array([0.6, -0.8])
    result = newton.hvp_demo()
    np.testing.assert_allclose(result["product"].numpy(), expected, rtol=0, atol=1e-12)


def test_power_iteration_estimate_and_residual():
    result = newton.hvp_demo()
    assert bool(torch.all(result["eigenvalues"] > 0))
    assert result["max_error"] <= result["tolerance"] == 1e-7
    assert result["eigen_error"] <= 1e-10
    assert result["residual"] <= 1e-10
    # With an indefinite matrix, largest magnitude can mean most negative.
    hessian = torch.diag(torch.tensor([2.0, -5.0], dtype=torch.float64))  # (2, 2)
    estimate, _ = newton.power_iteration(lambda v: hessian @ v,
                                        torch.ones(2, dtype=torch.float64), 40)  # scalar, (2,)
    assert estimate == pytest.approx(-5.0, abs=1e-10)


def test_script_transcript_matches_chapter_and_saved_evidence(tmp_path):
    """Exact text is the publication contract; residuals are bounds, never tiny digits."""
    result = subprocess.run([sys.executable, str(SCRIPT)], cwd=tmp_path,
                            env={**os.environ, "OMP_NUM_THREADS": "4", "PYTHONDONTWRITEBYTECODE": "1"},
                            capture_output=True, text=True, check=True, timeout=30)
    chapter = (ROOT / "tutorial/18_optimization_deep_dive.md").read_text()
    section = chapter.split("## 18.12 Second-order methods:", 1)[1].split("### 🔬 Do:", 1)[0]
    blocks = re.findall(r"<!-- newton-output:([A-F]) -->\n```text\n(.*?)\n```", section, re.DOTALL)
    assert [letter for letter, _ in blocks] == list("ABCDEF")
    published = "\n\n".join(block for _, block in blocks) + "\n"
    assert result.stdout == published
    assert result.stdout == (ROOT / "runs/18_newton/review_20261208_transcript.txt").read_text()
    assert not result.stderr
    assert not list(tmp_path.iterdir())


def test_chapter_hvp_snippet_executes_with_script_loss():
    chapter = (ROOT / "tutorial/18_optimization_deep_dive.md").read_text()
    section = chapter.split("## 18.12 Second-order methods:", 1)[1].split("### 🔬 Do:", 1)[0]
    snippet, = re.findall(r"```python\n(.*?)\n```", section, re.DOTALL)
    namespace = {"torch": torch, "tiny_loss": newton.tiny_loss}
    exec(compile(snippet, "chapter18_hvp_snippet", "exec"), namespace)
    torch.testing.assert_close(namespace["Hv"], newton.hvp_demo()["product"], rtol=0, atol=1e-12)
