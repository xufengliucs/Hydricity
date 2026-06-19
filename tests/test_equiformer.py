"""Test Equiformer implementation structure."""

import pytest


def test_equiformer_embedding_import():
    """Test that EquiformerEmbedding can be imported (will fail if dependencies missing)."""
    try:
        from hydricity.models import EquiformerEmbedding

        assert EquiformerEmbedding is not None
    except ImportError as e:
        assert any(dep in str(e) for dep in ("e3nn", "torch_scatter", "torch_geometric"))
        pytest.skip(f"Skipping Equiformer test due to missing dependencies: {e}")


def test_equiformer_hydricity_import():
    """Test that EquiformerHydricity can be imported."""
    try:
        from hydricity.models import EquiformerHydricity

        assert EquiformerHydricity is not None
    except ImportError as e:
        assert any(dep in str(e) for dep in ("e3nn", "torch_scatter", "torch_geometric"))
        pytest.skip(f"Skipping Equiformer test due to missing dependencies: {e}")


def test_equiformer_config():
    """Test that Equiformer config parameters are available."""
    from hydricity.config import (
        DEFAULT_IRREPS_IN, DEFAULT_IRREPS_OUT, DEFAULT_MAX_RADIUS,
        DEFAULT_NUMBER_OF_BASIS, DEFAULT_EQUIFORMER_NUM_LAYERS
    )

    assert DEFAULT_IRREPS_IN == "5x0e"
    assert "16x0e" in DEFAULT_IRREPS_OUT
    assert DEFAULT_MAX_RADIUS == 5.0
    assert DEFAULT_NUMBER_OF_BASIS == 128
    assert DEFAULT_EQUIFORMER_NUM_LAYERS == 3
