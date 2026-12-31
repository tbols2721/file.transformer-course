"""DEVELOPMENT failed-candidate diagnostic; never principal-study evidence."""
from pathlib import Path
import hashlib
import importlib.util
import numpy as np

archive = Path(__file__).resolve().parent
expected = {
    "svd.py": "8a713d2eb3a206b5665dbea4aa908feb089a706c7978a46c27255001ae8d1915",
    "PROTOCOL.md": "077c94eb5dc780cbdbaba99170dcabd20f6903901a300e1aa44ed42df950d1ef",
    "test_svd_development.py": "8709c6092fa6f24dbe1a9f6b3d0d54ce888b204024996594a7d0429cce2b5d66",
    "fixtures.py": "f639301eb268ad421c942002b35493ff6b0834deb4be2dd37388edd44ffeda27",
}
for name, digest in expected.items():
    assert hashlib.sha256((archive / name).read_bytes()).hexdigest() == digest, name
spec = importlib.util.spec_from_file_location("failed_candidate_svd", archive / "svd.py")
failed = importlib.util.module_from_spec(spec)
spec.loader.exec_module(failed)
tiny = float(np.nextafter(0., 1.))
a = np.zeros((5, 2), dtype=np.float64)
a[:4, 0] = 1.
a[4, 1] = tiny
r = failed.svd_direct(a, truncate_rtol=0.)
assert np.array_equal(r["raw_scales_sorted"], [2., tiny])
assert np.array_equal(r["singular_values"], [2., 0.])
assert r["discarded_indices"].tolist() == [1]
assert r["accepted"] is True
print("DEVELOPMENT: confirmed failed-candidate zero-cutoff defect; not principal evidence")
print("raw_scales_sorted_hex:", [float(v).hex() for v in r["raw_scales_sorted"]])
print("returned_scales_hex:", [float(v).hex() for v in r["singular_values"]])
print("discarded_indices:", r["discarded_indices"].tolist(), "accepted:", r["accepted"])
