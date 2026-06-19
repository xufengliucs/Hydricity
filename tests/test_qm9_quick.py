"""Lightweight checks for the QM9 integration modules."""

import ast
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_qm9_defaults_are_documented():
    config = (PROJECT_ROOT / "configs" / "experiment" / "schnet_qm9.yaml").read_text()

    assert 'dataset_type: "qm9"' in config
    assert 'target: "mu"' in config
    assert "HYDRICITY_QM9_ROOT" in config


def test_qm9_modules_parse():
    for path in [
        PROJECT_ROOT / "src" / "hydricity" / "models" / "gnn_models.py",
        PROJECT_ROOT / "src" / "hydricity" / "data" / "datasets" / "qm9.py",
        PROJECT_ROOT / "src" / "hydricity" / "train" / "module.py",
    ]:
        ast.parse(path.read_text())
