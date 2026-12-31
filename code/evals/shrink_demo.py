"""Intentionally false contract, outside pytest discovery. Exit 1 is evidence."""
from hypothesis import given, settings, strategies as st

@settings(max_examples=50, derandomize=True, database=None)
@given(st.lists(st.integers(0, 9), min_size=1, max_size=8))
def wrong_window_count(tokens):
    block = 1
    actual = max(0, len(tokens) - block)
    wrong = max(0, len(tokens) - block + 1)
    assert actual == wrong, 'an input window needs one additional target token'

if __name__ == '__main__':
    wrong_window_count()
