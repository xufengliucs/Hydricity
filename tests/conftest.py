import pytest
import torch
import numpy as np


@pytest.fixture
def sample_batch():
    """Create a sample batch for testing."""
    return {
        'z_h': [torch.tensor([1, 6, 8], dtype=torch.long)],
        'pos_h': [torch.randn(3, 3)],
        'z_c': [torch.tensor([1, 6, 8], dtype=torch.long)],
        'pos_c': [torch.randn(3, 3)],
        'y': torch.tensor([[100.0]])
    }


@pytest.fixture
def device():
    """Get available device."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture(autouse=True)
def set_random_seed():
    """Set random seed for reproducible tests."""
    torch.manual_seed(42)
    np.random.seed(42)