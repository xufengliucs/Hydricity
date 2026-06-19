"""Optional end-to-end checks for QM9 training."""

import os
from pathlib import Path

import pytest


pytest.importorskip("torch")
pytest.importorskip("pytorch_lightning")
pytest.importorskip("torch_geometric")


def qm9_root():
    return Path(os.environ.get("HYDRICITY_QM9_ROOT", "data/qm9"))


@pytest.mark.integration
def test_qm9_single_target_smoke():
    if not qm9_root().exists():
        pytest.skip("QM9 data is not available")

    import pytorch_lightning as pl

    from hydricity.train import HydricityLightningModule, QM9DataModule

    data_config = {
        "target": "mu",
        "batch_size": 32,
        "qm9_root": str(qm9_root()),
        "train_split": 0.8,
        "val_split": 0.1,
        "test_split": 0.1,
        "normalize_targets": True,
        "num_workers": 0,
    }
    data_module = QM9DataModule(data_config)
    data_module.setup()

    lightning_module = HydricityLightningModule(
        model_config={
            "type": "schnet",
            "hidden_channels": 64,
            "num_filters": 64,
            "num_interactions": 3,
            "num_gaussians": 50,
            "cutoff": 10.0,
        },
        optimizer_config={"lr": 1e-3, "weight_decay": 1e-4},
        scheduler_config={"factor": 0.5, "patience": 5},
        data_config={"dataset_type": "qm9", **data_config},
        target_stats=data_module.target_stats,
    )

    trainer = pl.Trainer(
        max_epochs=1,
        accelerator="auto",
        devices="auto",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        limit_train_batches=5,
        limit_val_batches=5,
        limit_test_batches=5,
    )
    trainer.fit(
        lightning_module,
        train_dataloaders=data_module.train_dataloader(),
        val_dataloaders=data_module.val_dataloader(),
    )
    trainer.test(lightning_module, dataloaders=data_module.test_dataloader())
