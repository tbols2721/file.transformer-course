"""Standard-library-only smoke test, including inside python:3.12-slim."""
import pathlib
import unittest


class Probe(unittest.TestCase):
    def test_repository_is_visible(self):
        root = pathlib.Path(__file__).resolve().parents[2]
        self.assertTrue((root / 'AUTHORING.md').is_file())
        self.assertTrue((root / 'code' / '02_train_reverse_task.py').is_file())

    def test_small_calculation(self):
        self.assertEqual(sum([1, 2, 3]), 6)


if __name__ == '__main__':
    unittest.main(verbosity=1)
