from typing import Any, Dict

import torch.nn as nn

from hydricity.models.gnn_models import (
    DimeNetHydricity,
    EquiformerQM9,
    SchNetHydricity,
    SchNetLocalHydricity,
    SchNetQM9,
)


def build_model(model_config: Dict[str, Any], dataset_type: str = "hydricity") -> nn.Module:
    """Build a model from a small config dictionary."""
    model_type = model_config.get("type", "schnet")

    if dataset_type == "qm9":
        return _build_qm9_model(model_type, model_config)
    return _build_hydricity_model(model_type, model_config)


def _build_qm9_model(model_type: str, config: Dict[str, Any]) -> nn.Module:
    if model_type == "schnet":
        return SchNetQM9(
            hidden_channels=config.get("hidden_channels", 128),
            num_filters=config.get("num_filters", 128),
            num_interactions=config.get("num_interactions", 6),
            num_gaussians=config.get("num_gaussians", 50),
            cutoff=config.get("cutoff", 10.0),
            out_channels=1,
        )
    if model_type == "equiformer":
        return EquiformerQM9(
            irreps_in=config.get("irreps_in", "5x0e"),
            irreps_out=config.get("irreps_out", "16x0e + 8x1e + 4x2e"),
            irreps_node_attr=config.get("irreps_node_attr", "5x0e"),
            max_radius=config.get("max_radius", 5.0),
            number_of_basis=config.get("number_of_basis", 128),
            radial_layers=config.get("radial_layers", 1),
            radial_neurons=config.get("radial_neurons", 64),
            num_neighbors=config.get("num_neighbors", 40.0),
            num_nodes=config.get("num_nodes", 100.0),
            num_layers=config.get("equiformer_num_layers", 3),
            out_channels=1,
        )
    raise ValueError(f"Model type {model_type} not supported for QM9")


def _build_hydricity_model(model_type: str, config: Dict[str, Any]) -> nn.Module:
    if model_type == "schnet":
        return SchNetHydricity(
            hidden_channels=config.get("hidden_channels", 128),
            num_filters=config.get("num_filters", 128),
            num_interactions=config.get("num_interactions", 6),
            num_gaussians=config.get("num_gaussians", 50),
            cutoff=config.get("cutoff", 10.0),
            fusion=config.get("fusion", "concat"),
            num_heads=config.get("num_heads", 4),
            multitask=config.get("multitask", False),
        )
    if model_type == "schnet_local":
        return SchNetLocalHydricity(
            hidden_channels=config.get("hidden_channels", 128),
            num_filters=config.get("num_filters", 128),
            num_interactions=config.get("num_interactions", 6),
            num_gaussians=config.get("num_gaussians", 50),
            cutoff=config.get("cutoff", 5.0),
            dropout=config.get("dropout", 0.0),
        )
    if model_type == "dimenet":
        return DimeNetHydricity(
            hidden_channels=config.get("hidden_channels", 128),
            num_blocks=config.get("num_blocks", 6),
            num_bilinear=config.get("num_bilinear", 8),
            num_spherical=config.get("num_spherical", 7),
            num_radial=config.get("num_radial", 6),
            cutoff=config.get("cutoff", 10.0),
            fusion=config.get("fusion", "concat"),
            num_heads=config.get("num_heads", 4),
            multitask=config.get("multitask", False),
        )
    raise ValueError(f"Unknown hydricity model type: {model_type}")
