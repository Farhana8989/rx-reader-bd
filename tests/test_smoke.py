"""Phase 1 smoke test: every module imports and paths are set."""

import importlib

import pytest

MODULES = [
    "rxreader",
    "rxreader.config",
    "rxreader.types",
    "rxreader.preprocess",
    "rxreader.detect",
    "rxreader.recognize",
    "rxreader.matcher",
    "rxreader.normalize",
    "rxreader.interactions",
    "rxreader.pipeline",
]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name):
    importlib.import_module(name)


def test_paths_point_inside_repo():
    from rxreader import config

    assert (config.ROOT / "PLAN.md").exists()
    assert config.RAW_DIR.parent == config.DATA_DIR
