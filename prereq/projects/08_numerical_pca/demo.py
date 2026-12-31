"""One hand-derived PCA fit; use the retained, hash-verified scientific archive.

Run this script directly with -I -B. No principal runner, retry, fallback,
materialized package, or numerical study is invoked. This learner directory
requires the surrounding repository and its accepted scientific archive.
"""
from pathlib import Path
import hashlib
import sys
import types

import numpy as np

PCA_SHA256 = "6222512f41916e918f961bf27c3d06b326b233b434fc5838e299063e7aded577"
HERE = Path(__file__).resolve().parent
if HERE.name == "project08_learner" and HERE.parent.name == "math" and HERE.parent.parent.name == "staging":
    WORKSPACE = HERE.parents[2]
elif HERE.name == "08_numerical_pca" and HERE.parent.name == "projects":
    WORKSPACE = HERE.parents[1]
else:
    raise ValueError("demo requires the declared staged learner or canonical learner layout")
PCA_FILE = WORKSPACE / "staging/math/project08/pca.py"
source = PCA_FILE.read_bytes()
if hashlib.sha256(source).hexdigest() != PCA_SHA256:
    raise ValueError("retained PCA source differs from accepted bytes")
pca = types.ModuleType("pca_learner_demo")
pca.__file__ = str(PCA_FILE)
sys.modules[pca.__name__] = pca
exec(compile(source, str(PCA_FILE), "exec"), pca.__dict__)

# Declared exact references, derived before execution:
# mean=(10,-2), centered Gram=diag(18,2), unique top projector=diag(1,0).
# Sample covariance eigenvalues=(6,2/3), explained ratios=(9/10,1/10).
# Training score squares=(9,9,0,0); held-out projection restores y=-2.
x = np.array([[13., -2.], [7., -2.], [10., -1.], [10., -3.]], dtype=np.float64)
y = np.array([[14., 1.], [8., -6.]], dtype=np.float64)
x_before, y_before = x.tobytes(), y.tobytes()
model = pca.fit_pca(x, 1, scaling="none", covariance_divisor="n-1")
training_scores = pca.transform(model, x)
heldout_scores = pca.transform(model, y)
restored = pca.inverse_transform(model, heldout_scores)
projected = pca.reconstruct(model, y)

# These comparisons check this declared example; they are not global error bounds.
references = [
    (model.mean, [10., -2.]),
    (model.scales, [1., 1.]),
    (model.components @ model.components.T, [[1., 0.], [0., 0.]]),
    (model.covariance_eigenvalues, [6., 2./3.]),
    (model.explained_variance_ratios, [.9, .1]),
    (training_scores[:, 0] ** 2, [9., 9., 0., 0.]),
    (heldout_scores[:, 0] ** 2, [16., 4.]),
    (projected, [[14., -2.], [8., -2.]]),
    (restored, [[14., -2.], [8., -2.]]),
    (np.sum((y - projected) ** 2, axis=1), [9., 16.]),
]
for actual, expected in references:
    if not np.allclose(actual, np.array(expected, dtype=np.float64), rtol=0., atol=1e-12):
        raise AssertionError("declared hand prediction differs from this demo result")
if x.tobytes() != x_before or y.tobytes() != y_before:
    raise AssertionError("demo caller input changed")

def row(values):
    # Six decimal places describe a rounded display, not exact stored values.
    return " ".join(f"{float(value):.6f}" for value in values)

print("training mean:", row(model.mean))
print("sample covariance eigenvalues:", row(model.covariance_eigenvalues))
print("explained ratios:", row(model.explained_variance_ratios))
print("training score squares:", row(training_scores[:, 0] ** 2))
print("held-out score squares:", row(heldout_scores[:, 0] ** 2))
for index, values in enumerate(projected, start=1):
    print(f"held-out reconstruction {index}:", row(values))
print("held-out residual squares:", row(np.sum((y - projected) ** 2, axis=1)))
print("caller inputs unchanged:", x.tobytes() == x_before and y.tobytes() == y_before)
