"""Smoke test for the installed distribution and its shared package."""

from importlib.metadata import version

from assetpulse import core


def test_installed_package_exposes_core() -> None:
    assert version("assetpulse")
    assert core.__package__ == "assetpulse.core"
