import torch
import torch.nn as nn
from typing import Any, Dict, List

from .embeddings import DimeNetEmbedding, SchNetEmbedding, EquiformerEmbedding
from .fusions import ConcatFusion, CrossAttentionFusion
from .heads import BaseTaskHead, MultiTaskHead


def _to_batch_indices(batch_list: List[torch.Tensor]) -> torch.Tensor:
    if not batch_list:
        return torch.tensor([], dtype=torch.long)
    device = batch_list[0].device
    index_list = [torch.full((x.size(0),), i, dtype=torch.long, device=device)
                  for i, x in enumerate(batch_list)]
    return torch.cat(index_list, dim=0)


class HydricityModel(nn.Module):
    """Composable hydricity model with embedding, fusion, and prediction layers."""

    def __init__(self, embedding: nn.Module, fusion: nn.Module, head: nn.Module):
        super().__init__()
        self.embedding = embedding
        self.fusion = fusion
        self.head = head

    def forward(self, batch: Dict[str, Any]):
        z_h = batch['z_h']
        pos_h = batch['pos_h']
        z_c = batch['z_c']
        pos_c = batch['pos_c']

        batch_h = _to_batch_indices(pos_h)
        batch_c = _to_batch_indices(pos_c)

        z_h_flat = torch.cat(z_h, dim=0)
        pos_h_flat = torch.cat(pos_h, dim=0)
        z_c_flat = torch.cat(z_c, dim=0)
        pos_c_flat = torch.cat(pos_c, dim=0)

        h_h = self.embedding.encode(z_h_flat, pos_h_flat, batch_h)
        h_c = self.embedding.encode(z_c_flat, pos_c_flat, batch_c)

        fused = self.fusion(h_h, h_c)
        return self.head(fused)


class SchNetHydricity(HydricityModel):
    """SchNet-based hydricity predictor."""

    def __init__(self, hidden_channels: int = 128, num_filters: int = 128,
                 num_interactions: int = 6, num_gaussians: int = 50,
                 cutoff: float = 10.0, fusion: str = 'concat',
                 num_heads: int = 4, multitask: bool = False):
        embedding = SchNetEmbedding(
            hidden_channels=hidden_channels,
            num_filters=num_filters,
            num_interactions=num_interactions,
            num_gaussians=num_gaussians,
            cutoff=cutoff,
        )

        if fusion == 'cross_attention':
            fusion_module = CrossAttentionFusion(hidden_channels, num_heads=num_heads)
        else:
            fusion_module = ConcatFusion(hidden_channels)

        head = MultiTaskHead(fusion_module.output_dim, hidden_channels) if multitask else BaseTaskHead(fusion_module.output_dim, hidden_channels)
        super().__init__(embedding, fusion_module, head)


class SchNetLocalHydricity(nn.Module):
    """SchNet predictor using graph-level and first-atom local features."""

    def __init__(
        self,
        hidden_channels: int = 128,
        num_filters: int = 128,
        num_interactions: int = 6,
        num_gaussians: int = 50,
        cutoff: float = 5.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.embedding = SchNetEmbedding(
            hidden_channels=hidden_channels,
            num_filters=num_filters,
            num_interactions=num_interactions,
            num_gaussians=num_gaussians,
            cutoff=cutoff,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_channels * 8, hidden_channels),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.SiLU(),
            nn.Linear(hidden_channels // 2, 1),
        )

    def _atom_embeddings(self, z: torch.Tensor, pos: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        encoder = self.embedding.encoder
        h = encoder.embedding(z)
        edge_index, edge_weight = encoder.interaction_graph(pos, batch)
        edge_attr = encoder.distance_expansion(edge_weight)
        for interaction in encoder.interactions:
            h = h + interaction(h, edge_index, edge_weight, edge_attr)
        return h

    @staticmethod
    def _first_atom_indices(pos_list: List[torch.Tensor], device: torch.device) -> torch.Tensor:
        lengths = torch.tensor([pos.size(0) for pos in pos_list], dtype=torch.long, device=device)
        return torch.cat([torch.zeros(1, dtype=torch.long, device=device), lengths.cumsum(0)[:-1]])

    def forward(self, batch: Dict[str, Any]):
        z_h = batch["z_h"]
        pos_h = batch["pos_h"]
        z_c = batch["z_c"]
        pos_c = batch["pos_c"]

        batch_h = _to_batch_indices(pos_h)
        batch_c = _to_batch_indices(pos_c)

        z_h_flat = torch.cat(z_h, dim=0)
        pos_h_flat = torch.cat(pos_h, dim=0)
        z_c_flat = torch.cat(z_c, dim=0)
        pos_c_flat = torch.cat(pos_c, dim=0)

        h_h_atoms = self._atom_embeddings(z_h_flat, pos_h_flat, batch_h)
        h_c_atoms = self._atom_embeddings(z_c_flat, pos_c_flat, batch_c)

        g_h = torch.zeros(len(pos_h), h_h_atoms.size(-1), device=h_h_atoms.device)
        g_c = torch.zeros(len(pos_c), h_c_atoms.size(-1), device=h_c_atoms.device)
        h_counts = torch.bincount(batch_h, minlength=len(pos_h)).clamp_min(1).unsqueeze(-1)
        c_counts = torch.bincount(batch_c, minlength=len(pos_c)).clamp_min(1).unsqueeze(-1)
        g_h = g_h.index_add(0, batch_h, h_h_atoms) / h_counts
        g_c = g_c.index_add(0, batch_c, h_c_atoms) / c_counts

        local_h = h_h_atoms[self._first_atom_indices(pos_h, h_h_atoms.device)]
        local_c = h_c_atoms[self._first_atom_indices(pos_c, h_c_atoms.device)]

        feat_h = torch.cat([g_h, local_h], dim=-1)
        feat_c = torch.cat([g_c, local_c], dim=-1)
        diff = feat_c - feat_h
        return self.head(torch.cat([feat_c, feat_h, diff, diff.abs()], dim=-1))


class DimeNetHydricity(HydricityModel):
    """DimeNet++-based hydricity predictor."""

    def __init__(self, hidden_channels: int = 128, num_blocks: int = 6,
                 num_bilinear: int = 8, num_spherical: int = 7,
                 num_radial: int = 6, cutoff: float = 10.0,
                 fusion: str = 'concat', num_heads: int = 4,
                 multitask: bool = False):
        embedding = DimeNetEmbedding(
            hidden_channels=hidden_channels,
            num_blocks=num_blocks,
            num_bilinear=num_bilinear,
            num_spherical=num_spherical,
            num_radial=num_radial,
            cutoff=cutoff,
        )

        if fusion == 'cross_attention':
            fusion_module = CrossAttentionFusion(hidden_channels, num_heads=num_heads)
        else:
            fusion_module = ConcatFusion(hidden_channels)

        head = MultiTaskHead(fusion_module.output_dim, hidden_channels) if multitask else BaseTaskHead(fusion_module.output_dim, hidden_channels)
        super().__init__(embedding, fusion_module, head)


class SchNetQM9(nn.Module):
    """SchNet model for QM9 single molecule property prediction."""

    def __init__(self, hidden_channels: int = 128, num_filters: int = 128,
                 num_interactions: int = 6, num_gaussians: int = 50,
                 cutoff: float = 10.0, out_channels: int = 1):
        super().__init__()
        self.embedding = SchNetEmbedding(
            hidden_channels=hidden_channels,
            num_filters=num_filters,
            num_interactions=num_interactions,
            num_gaussians=num_gaussians,
            cutoff=cutoff,
        )
        self.head = BaseTaskHead(hidden_channels, out_channels)

    def forward(self, batch):
        # For QM9, batch is a single Data object, not a dict
        z = batch.z
        pos = batch.pos
        batch_indices = batch.batch

        h = self.embedding.encode(z, pos, batch_indices)
        return self.head(h)


class EquiformerQM9(nn.Module):
    """Equiformer model for QM9 single molecule property prediction."""

    def __init__(self, irreps_in: str = "5x0e", irreps_out: str = "16x0e + 8x1e + 4x2e",
                 irreps_node_attr: str = "5x0e", max_radius: float = 5.0,
                 number_of_basis: int = 128, radial_layers: int = 1,
                 radial_neurons: int = 64, num_neighbors: float = 40.0,
                 num_nodes: float = 100.0, num_layers: int = 3,
                 out_channels: int = 1):
        super().__init__()
        self.embedding = EquiformerEmbedding(
            irreps_in=irreps_in,
            irreps_out=irreps_out,
            irreps_node_attr=irreps_node_attr,
            max_radius=max_radius,
            number_of_basis=number_of_basis,
            radial_layers=radial_layers,
            radial_neurons=radial_neurons,
            num_neighbors=num_neighbors,
            num_nodes=num_nodes,
            num_layers=num_layers,
        )
        self.head = BaseTaskHead(128, out_channels)

    def forward(self, batch):
        z = batch.z
        pos = batch.pos
        batch_indices = batch.batch

        h = self.embedding.encode(z, pos, batch_indices)
        return self.head(h)


class EquiformerHydricity(HydricityModel):
    """Equiformer-based hydricity predictor."""

    def __init__(self, irreps_in: str = "5x0e", irreps_out: str = "16x0e + 8x1e + 4x2e",
                 irreps_node_attr: str = "5x0e", max_radius: float = 5.0,
                 number_of_basis: int = 128, radial_layers: int = 1,
                 radial_neurons: int = 64, num_neighbors: float = 40.0,
                 num_nodes: float = 100.0, num_layers: int = 3,
                 fusion: str = 'concat', num_heads: int = 4,
                 multitask: bool = False):
        embedding = EquiformerEmbedding(
            irreps_in=irreps_in,
            irreps_out=irreps_out,
            irreps_node_attr=irreps_node_attr,
            max_radius=max_radius,
            number_of_basis=number_of_basis,
            radial_layers=radial_layers,
            radial_neurons=radial_neurons,
            num_neighbors=num_neighbors,
            num_nodes=num_nodes,
            num_layers=num_layers,
        )

        # Use the output dimension from EquiformerEmbedding (128 as set in the projection layer)
        hidden_channels = 128

        if fusion == 'cross_attention':
            fusion_module = CrossAttentionFusion(hidden_channels, num_heads=num_heads)
        else:
            fusion_module = ConcatFusion(hidden_channels)

        head = MultiTaskHead(fusion_module.output_dim, hidden_channels) if multitask else BaseTaskHead(fusion_module.output_dim, hidden_channels)
        super().__init__(embedding, fusion_module, head)
