"""Tests for the names that the packages export."""

import importlib

import pytest


@pytest.mark.parametrize(
    "name",
    [
        "config",
        "layers",
        "modeling",
        "modeling.backbones",
        "modeling.heads",
        "modeling.losses",
        "modeling.meta_arch",
    ],
)
def test_exported_names_exist(name: str) -> None:
    package = importlib.import_module(f"fast_reid.fastreid.{name}")

    assert package.__all__
    assert [n for n in package.__all__ if not hasattr(package, n)] == []
