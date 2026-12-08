"""
Injects GTC in to the doctest namespace for pytest.
"""
import os
import sys

import pytest

# This environment variable must be defined before GTC is imported
os.environ['GTC_RUNNING_TESTS'] = 'true'

from GTC import *


def skip_if_odrpack_not_installable():
    """Used by `line_fit_odr` to decide if the doctest should be skipped.

    odrpack provides wheels on PyPI only for Python 3.10+.

    This function gets inserted into the `doctest_namespace` dict,
    because it is in the globals() dict (see `add_gtc` below).
    """
    if sys.version_info[:2] < (3, 10):
        pytest.skip("requires Python 3.10+ for odrpack")


@pytest.fixture(autouse=True)
def add_gtc(doctest_namespace):
    for key, val in globals().items():
        if key.startswith('_'):
            continue
        doctest_namespace[key] = val
