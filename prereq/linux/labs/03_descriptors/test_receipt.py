"""Checker schema/preflight negatives; native fixture observations are supplied independently."""
from contextlib import redirect_stdout
import io
import json
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"tools"))


class ReceiptFailures(unittest.TestCase):
    def test_duplicate_keys_and_nonfinite_values_rejected(self):
        import check_descriptors as checker
        with tempfile.TemporaryDirectory(prefix="linux015-json-failure-") as directory:
            path=Path(directory)/"receipt.json"
            for raw in ['{"ok":true,"ok":true}','{"x":NaN}','{"x":Infinity}']:
                path.write_text(raw)
                with self.assertRaises(ValueError):checker.load(path)

    def test_oversized_record_rejected_before_parsing(self):
        import check_descriptors as checker
        with tempfile.TemporaryDirectory(prefix="linux015-json-budget-") as directory:
            path=Path(directory)/"receipt.json";path.write_bytes(b" "*262145)
            with self.assertRaisesRegex(ValueError,"byte limit"):checker.load(path)

    def test_output_preflight_failure_prevents_probe_or_runtime(self):
        import check_descriptors as checker
        with tempfile.TemporaryDirectory(prefix="linux015-preflight-") as directory:
            existing=Path(directory)/"existing.json";existing.write_bytes(b"preserve")
            for target in [existing,Path(directory)/"missing-parent"/"new.json"]:
                with redirect_stdout(io.StringIO()),patch.object(sys,"argv",["checker","--output",str(target)]),patch.object(checker,"run") as run,patch.object(checker,"runtime") as runtime:
                    self.assertEqual(checker.main(),1);run.assert_not_called();runtime.assert_not_called()
            self.assertEqual(existing.read_bytes(),b"preserve")

    def test_type_sensitive_equality_does_not_conflate_bool_float_or_count(self):
        import contract
        self.assertFalse(contract.exact({"count":1},{"count":True}))
        self.assertFalse(contract.exact({"count":1},{"count":1.0}))
        self.assertTrue(contract.exact({"count":1},{"count":1}))
