import resolve


def test_package_exposes_version() -> None:
    assert resolve.__version__ == "0.1.0"
