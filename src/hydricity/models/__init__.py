"""Model exports with lazy imports for optional GNN dependencies."""

_EXPORTS = {
    "BaseTaskHead": ("hydricity.models.heads", "BaseTaskHead"),
    "ConcatFusion": ("hydricity.models.fusions", "ConcatFusion"),
    "CrossAttentionFusion": ("hydricity.models.fusions", "CrossAttentionFusion"),
    "DimeNetEmbedding": ("hydricity.models.embeddings", "DimeNetEmbedding"),
    "DimeNetHydricity": ("hydricity.models.gnn_models", "DimeNetHydricity"),
    "EquiformerEmbedding": ("hydricity.models.embeddings", "EquiformerEmbedding"),
    "EquiformerHydricity": ("hydricity.models.gnn_models", "EquiformerHydricity"),
    "EquiformerQM9": ("hydricity.models.gnn_models", "EquiformerQM9"),
    "LinearHydricityRegressor": ("hydricity.models.linear", "LinearHydricityRegressor"),
    "MultiTaskHead": ("hydricity.models.heads", "MultiTaskHead"),
    "SchNetEmbedding": ("hydricity.models.embeddings", "SchNetEmbedding"),
    "SchNetHydricity": ("hydricity.models.gnn_models", "SchNetHydricity"),
    "SchNetLocalHydricity": ("hydricity.models.gnn_models", "SchNetLocalHydricity"),
    "SchNetQM9": ("hydricity.models.gnn_models", "SchNetQM9"),
    "build_model": ("hydricity.models.factory", "build_model"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module_name, attr_name = _EXPORTS[name]
    module = __import__(module_name, fromlist=[attr_name])
    return getattr(module, attr_name)
