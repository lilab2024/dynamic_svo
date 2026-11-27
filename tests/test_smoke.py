import sys

import dynamic_svo


def test_package_version():
    assert dynamic_svo.__version__ == "0.1.0"


def test_python_version():
    assert sys.version_info[:2] == (3, 11)
