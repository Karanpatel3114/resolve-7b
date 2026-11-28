from importlib.metadata import version

import resolve


def test_package_version_matches_metadata() -> None:
    assert resolve.__version__ == version("resolve")
