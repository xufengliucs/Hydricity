import pytest
import torch

pytest.importorskip("torch_geometric")
pytest.importorskip("pytorch_lightning")

from hydricity.models.gnn_models import SchNetHydricity
from hydricity.data.datasets import HydricityPairDataset
from hydricity.train import HydricityLightningModule
from hydricity.config.config import ModelConfig, OptimizerConfig, SchedulerConfig


class TestSchNetHydricity:
    """Test SchNet model."""

    def test_model_initialization(self):
        model = SchNetHydricity(hidden_channels=64, num_interactions=3)
        assert isinstance(model, torch.nn.Module)

    def test_forward_pass(self):
        model = SchNetHydricity(hidden_channels=64, num_interactions=3)

        # Create dummy batch
        batch = {
            'z_h': [torch.tensor([1, 6, 8], dtype=torch.long)],
            'pos_h': [torch.randn(3, 3)],
            'z_c': [torch.tensor([1, 6, 8], dtype=torch.long)],
            'pos_c': [torch.randn(3, 3)],
            'y': torch.tensor([[100.0]])
        }

        output = model(batch)
        assert output.shape == (1, 1)


class TestLightningModule:
    """Test PyTorch Lightning module."""

    def test_module_initialization(self):
        model_config = ModelConfig(type="schnet", hidden_channels=64)
        optimizer_config = OptimizerConfig(lr=1e-3)
        scheduler_config = SchedulerConfig()

        module = HydricityLightningModule(
            model_config=model_config.__dict__,
            optimizer_config=optimizer_config.__dict__,
            scheduler_config=scheduler_config.__dict__,
            data_config={},
            target_stats={'mean': 0.0, 'std': 1.0}
        )

        assert isinstance(module, torch.nn.Module)

    def test_configure_optimizers(self):
        model_config = ModelConfig()
        optimizer_config = OptimizerConfig()
        scheduler_config = SchedulerConfig()

        module = HydricityLightningModule(
            model_config=model_config.__dict__,
            optimizer_config=optimizer_config.__dict__,
            scheduler_config=scheduler_config.__dict__,
            data_config={},
            target_stats={'mean': 0.0, 'std': 1.0}
        )

        optimizers = module.configure_optimizers()
        assert 'optimizer' in optimizers
        assert 'lr_scheduler' in optimizers


class TestDataset:
    """Test dataset functionality."""

    def test_dataset_creation(self):
        # This would require actual data files
        # For now, just test the class can be instantiated
        pass

    def test_delta_hydricity_normalization(self):
        all_dicts = {
            'folder': {
                'mol1': {
                    'wB97MV': {
                        'hydride': {'atoms': ['H', 'O'], 'coords': [[0, 0, 0], [1, 0, 0]]},
                        'cation': {'atoms': ['H', 'C'], 'coords': [[0, 0, 0], [1, 0, 0]]},
                        'hydricity': 50.0,
                    },
                    'Freq': {'hydricity': 20.0},
                }
            }
        }

        dataset = HydricityPairDataset(
            all_dicts,
            task_type='delta_hydricity',
            split='train',
            train_mols={'mol1'},
            normalize_targets=False,
        )
        assert len(dataset) == 1
        assert torch.allclose(dataset[0].y, torch.tensor([30.0]))

        dataset_norm = HydricityPairDataset(
            all_dicts,
            task_type='delta_hydricity',
            split='train',
            train_mols={'mol1'},
            normalize_targets=True,
            target_stats={'mean': 10.0, 'std': 10.0},
        )
        assert torch.allclose(dataset_norm[0].y, torch.tensor([2.0]))


if __name__ == "__main__":
    pytest.main([__file__])
