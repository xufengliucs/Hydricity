#!/usr/bin/env python3

from pathlib import Path

import hydra
from omegaconf import DictConfig
import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping

from hydricity.data import build_pair_df, load_all_dicts
from hydricity.models import LinearHydricityRegressor
from hydricity.train import HydricityDataModule, HydricityLightningModule, QM9DataModule
from hydricity.utils.visualization import create_experiment_dir, save_config, setup_logging


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def train(cfg: DictConfig) -> None:
    """Main training function."""

    exp_config = cfg

    # Setup experiment directory
    exp_dir = create_experiment_dir(experiment_name=exp_config.name)
    setup_logging(log_file=str(exp_dir / "train.log"))

    # Save configuration
    save_config(cfg, exp_dir)

    if exp_config.model.get("type") == "linear_regression":
        run_linear_regression(exp_config, exp_dir)
        print(f"Training completed. Results saved to {exp_dir}")
        return

    dataset_type = exp_config.data.get('dataset_type', 'hydricity')
    if dataset_type == 'qm9':
        data_module = QM9DataModule(exp_config.data)
    else:
        data_module = HydricityDataModule(exp_config.data)

    data_module.setup()

    model = HydricityLightningModule(
        model_config=exp_config.model,
        optimizer_config=exp_config.optimizer,
        scheduler_config=exp_config.scheduler,
        data_config=exp_config.data,
        target_stats=data_module.target_stats
    )

    checkpoint_callback = ModelCheckpoint(
        dirpath=exp_dir / "checkpoints",
        filename='{epoch}-{val_loss:.2f}',
        monitor='val_loss',
        mode='min',
        save_top_k=3
    )

    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=20,
        mode='min'
    )

    logger = None
    if exp_config.trainer.get('logger', 'none') == "wandb":
        logger = WandbLogger(
            project="hydricity",
            name=exp_config.name,
            save_dir=str(exp_dir)
        )

    trainer = pl.Trainer(
        max_epochs=exp_config.trainer.get('max_epochs', 50),
        accelerator=exp_config.trainer.get('accelerator', 'auto'),
        devices=exp_config.trainer.get('devices', 1),
        strategy=exp_config.trainer.get('strategy', 'auto'),
        logger=logger,
        log_every_n_steps=exp_config.trainer.get('log_every_n_steps', 10),
        callbacks=[checkpoint_callback, early_stopping]
    )

    trainer.fit(model, data_module)
    trainer.test(model, data_module)

    print(f"Training completed. Results saved to {exp_dir}")


def run_linear_regression(cfg: DictConfig, exp_dir: Path) -> None:
    train_table = load_hydricity_table(cfg.data)
    model = LinearHydricityRegressor(
        feature_columns=list(cfg.model.get("feature_columns", [])) or None,
        target_column=cfg.model.get("target_column", "hydricity"),
        test_size=cfg.trainer.get("test_size", 0.2),
        random_state=cfg.trainer.get("seed", 42),
    )
    metrics = {"holdout": model.fit(train_table)}

    for name, paths in cfg.data.get("test_data_paths", {}).items():
        test_table = load_hydricity_table(
            {
                "data_paths": paths,
                "target_method": cfg.data.get("target_method", "wB97MV"),
                "feature_methods": cfg.data.get("feature_methods", []),
            }
        )
        metrics[name] = model.evaluate_dataframe(test_table)

    model.save_outputs(exp_dir, metrics, train_table)
    for name, values in metrics.items():
        print(
            f"{name}: n={values['n']}, "
            f"MAE={values['mae']:.3f}, RMSE={values['rmse']:.3f}, R2={values['r2']:.4f}"
        )


def load_hydricity_table(data_config) -> object:
    combined = {}
    for path in data_config.get("data_paths", []):
        combined.update(load_all_dicts(path))
    if not combined:
        raise ValueError("No hydricity data paths were loaded.")
    return build_pair_df(
        combined,
        target_method=data_config.get("target_method", "wB97MV"),
        feature_methods=list(data_config.get("feature_methods", [])) or None,
    )


if __name__ == "__main__":
    train()
