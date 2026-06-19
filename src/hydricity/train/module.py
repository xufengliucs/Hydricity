import logging
from typing import Any, Dict

import pytorch_lightning as pl
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau

from hydricity.models.factory import build_model


logger = logging.getLogger(__name__)

try:
    from torchmetrics import MeanAbsoluteError, MeanSquaredError
except ImportError:
    MeanAbsoluteError = None
    MeanSquaredError = None


class HydricityLightningModule(pl.LightningModule):
    """Lightning training module shared by hydricity and QM9 tasks."""

    def __init__(
        self,
        model_config: Dict[str, Any],
        optimizer_config: Dict[str, Any],
        scheduler_config: Dict[str, Any],
        data_config: Dict[str, Any] = None,
        target_stats: Dict[str, float] = None,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.data_config = data_config or {}
        self.optimizer_config = optimizer_config
        self.scheduler_config = scheduler_config
        self.target_stats = target_stats or {"mean": 0.0, "std": 1.0}
        self.model = build_model(model_config, self.data_config.get("dataset_type", "hydricity"))
        self.criterion = nn.MSELoss()
        self._init_metrics()

    def _init_metrics(self):
        if MeanAbsoluteError is None:
            self.train_mae = self.train_mse = None
            self.val_mae = self.val_mse = None
            self.test_mae = self.test_mse = None
            return
        self.train_mae = MeanAbsoluteError()
        self.train_mse = MeanSquaredError()
        self.val_mae = MeanAbsoluteError()
        self.val_mse = MeanSquaredError()
        self.test_mae = MeanAbsoluteError()
        self.test_mse = MeanSquaredError()

    def forward(self, batch):
        return self.model(batch)

    def predict_step(self, batch, batch_idx):
        y_pred = self(batch).squeeze()
        if self.data_config.get("normalize_targets", False):
            y_pred = y_pred * self.target_stats["std"] + self.target_stats["mean"]
        if self._uses_final_hydricity_target(batch):
            y_pred = y_pred + batch["ref_hydricity"].squeeze()
        return y_pred

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._shared_step(batch, "val")

    def test_step(self, batch, batch_idx):
        return self._shared_step(batch, "test")

    def _shared_step(self, batch, stage: str):
        y_pred = self(batch).squeeze()
        y_true = batch["y"].squeeze()
        if self._uses_final_hydricity_target(batch):
            y_pred = self._to_final_hydricity(y_pred, batch)
            y_true = self._to_final_hydricity(y_true, batch)
        loss = self.criterion(y_pred, y_true)
        self.log(f"{stage}_loss", loss, prog_bar=stage != "test")

        mae_metric = getattr(self, f"{stage}_mae", None)
        mse_metric = getattr(self, f"{stage}_mse", None)
        if mae_metric is not None and mse_metric is not None:
            mae = mae_metric(y_pred, y_true)
            mse = mse_metric(y_pred, y_true)
            self.log(f"{stage}_mae", mae, prog_bar=stage != "test")
            self.log(f"{stage}_rmse", torch.sqrt(mse), prog_bar=stage != "test")
        return loss

    def _uses_final_hydricity_target(self, batch) -> bool:
        return (
            self.data_config.get("task_type") == "delta_hydricity"
            and self.data_config.get("loss_target", "delta") == "hydricity"
            and "ref_hydricity" in batch
        )

    def _to_final_hydricity(self, values: torch.Tensor, batch) -> torch.Tensor:
        if self.data_config.get("normalize_targets", False):
            values = values * self.target_stats["std"] + self.target_stats["mean"]
        return values + batch["ref_hydricity"].squeeze()

    def on_train_epoch_end(self):
        self._log_epoch_metrics("train")

    def on_validation_epoch_end(self):
        self._log_epoch_metrics("val")

    def on_test_epoch_end(self):
        self._log_epoch_metrics("test")

    def _log_epoch_metrics(self, stage: str):
        mae_metric = getattr(self, f"{stage}_mae", None)
        mse_metric = getattr(self, f"{stage}_mse", None)
        if mae_metric is None or mse_metric is None:
            return
        mae = mae_metric.compute()
        mse = mse_metric.compute()
        logger.info(
            "Epoch metrics",
            extra={
                "stage": stage,
                "epoch": self.current_epoch,
                f"{stage}_mae": mae.item(),
                f"{stage}_rmse": torch.sqrt(mse).item(),
            },
        )
        mae_metric.reset()
        mse_metric.reset()

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(
            self.parameters(),
            lr=self.optimizer_config.get("lr", 1e-3),
            weight_decay=self.optimizer_config.get("weight_decay", 0),
        )
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=self.scheduler_config.get("factor", 0.5),
            patience=self.scheduler_config.get("patience", 10),
            min_lr=self.scheduler_config.get("min_lr", 1e-6),
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "monitor": "val_loss"},
        }
