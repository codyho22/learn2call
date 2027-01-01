"""Checks that the project is installed correctly. Real tests arrive with the agent."""
import sys
from importlib.metadata import version

import learn2call


def test_package_is_installed():
    assert learn2call.__doc__
    assert version("learn2call")


def test_python_version_works_with_tau2_bench():
    assert (3, 12) <= sys.version_info[:2] < (3, 14)
