import pytest

# Chapter 60's property tests need Hypothesis (in requirements.txt). If it is missing,
# the non-property tests still run and test_properties.py reports a skip with the
# install command, instead of the whole suite failing at collection.
try:
    from hypothesis import settings
except ModuleNotFoundError:
    settings = None
else:
    settings.register_profile('ch60', max_examples=30, deadline=None, derandomize=True, database=None)
    settings.load_profile('ch60')

def pytest_addoption(parser):
    parser.addoption('--update-goldens', action='store_true', default=False,
                     help='Explicitly regenerate Chapter 60 golden candidate')

def pytest_configure(config):
    for name in ('gpu', 'slow', 'spark'):
        config.addinivalue_line('markers', f'{name}: explicitly selected environment/workload')
