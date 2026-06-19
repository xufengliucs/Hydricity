import torch
import torch.nn as nn
from torch_geometric.nn import SchNet, global_mean_pool


class BaseEmbedding(nn.Module):
    """Base class for a molecular graph embedding module."""

    def encode(self, z: torch.Tensor, pos: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError()


class SchNetEmbedding(BaseEmbedding):
    """SchNet embedding module for graph-level representations."""

    def __init__(self, hidden_channels: int = 128, num_filters: int = 128,
                 num_interactions: int = 6, num_gaussians: int = 50,
                 cutoff: float = 10.0):
        super().__init__()
        self.encoder = SchNet(
            hidden_channels=hidden_channels,
            num_filters=num_filters,
            num_interactions=num_interactions,
            num_gaussians=num_gaussians,
            cutoff=cutoff,
        )

    def encode(self, z: torch.Tensor, pos: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        h = self.encoder.embedding(z)
        edge_index, edge_weight = self.encoder.interaction_graph(pos, batch)
        edge_attr = self.encoder.distance_expansion(edge_weight)

        for interaction in self.encoder.interactions:
            h = h + interaction(h, edge_index, edge_weight, edge_attr)

        return global_mean_pool(h, batch)


class DimeNetEmbedding(BaseEmbedding):
    """DimeNet++ embedding module for graph-level representations."""

    def __init__(self, hidden_channels: int = 128, num_blocks: int = 6,
                 num_bilinear: int = 8, num_spherical: int = 7,
                 num_radial: int = 6, cutoff: float = 10.0):
        super().__init__()
        from torch_geometric.nn import DimeNetPlusPlus

        self.encoder = DimeNetPlusPlus(
            hidden_channels=hidden_channels,
            num_blocks=num_blocks,
            num_bilinear=num_bilinear,
            num_spherical=num_spherical,
            num_radial=num_radial,
            cutoff=cutoff,
            out_channels=hidden_channels,
        )

    def encode(self, z: torch.Tensor, pos: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        embeddings = self.encoder(z, pos, batch)
        if embeddings.size(0) == batch.numel():
            return global_mean_pool(embeddings, batch)
        return embeddings


class EquiformerEmbedding(BaseEmbedding):
    """Equiformer embedding module for E(3)-equivariant graph representations."""

    def __init__(self, irreps_in: str = "5x0e", irreps_out: str = "16x0e + 8x1e + 4x2e",
                 irreps_node_attr: str = "5x0e", max_radius: float = 5.0,
                 number_of_basis: int = 128, radial_layers: int = 1,
                 radial_neurons: int = 64, num_neighbors: float = 40.0,
                 num_nodes: float = 100.0, num_layers: int = 3):
        super().__init__()

        try:
            from e3nn import o3
            from e3nn.nn import FullyConnectedNet
            from torch_geometric.nn import radius_graph
            import torch_scatter
        except ImportError as e:
            raise ImportError(
                f"EquiformerEmbedding requires additional dependencies: {e}. "
                "Install with: pip install e3nn torch-scatter"
            )

        self.irreps_in = o3.Irreps(irreps_in)
        self.irreps_out = o3.Irreps(irreps_out)
        self.irreps_node_attr = o3.Irreps(irreps_node_attr)
        self.max_radius = max_radius
        self.number_of_basis = number_of_basis
        self.num_neighbors = num_neighbors
        self.num_nodes = num_nodes

        # Node embedding
        self.node_embedding = torch.nn.Embedding(100, self.irreps_in.dim)  # Assuming max atomic number 100

        # Spherical harmonics and radial basis
        self.sh = o3.SphericalHarmonics(irreps_out="1x0e + 1x1e + 1x2e", normalize=True, normalization='component')
        self.radial_basis = RadialBasis(number_of_basis, radial_layers, radial_neurons, max_radius)

        # Equiformer layers
        self.layers = torch.nn.ModuleList()
        irreps_current = self.irreps_in

        for _ in range(num_layers):
            layer = EquiformerLayer(
                irreps_in=irreps_current,
                irreps_out=self.irreps_out,
                irreps_node_attr=self.irreps_node_attr,
                number_of_basis=number_of_basis,
                radial_layers=radial_layers,
                radial_neurons=radial_neurons,
                max_radius=max_radius
            )
            self.layers.append(layer)
            irreps_current = self.irreps_out

        # Output projection to scalar features for pooling
        self.output_proj = torch.nn.Linear(self.irreps_out.dim, 128)

    def encode(self, z: torch.Tensor, pos: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        # Import here to handle missing dependencies gracefully
        try:
            from torch_geometric.nn import radius_graph
            import torch_scatter
        except ImportError:
            raise ImportError("EquiformerEmbedding requires torch_geometric and torch_scatter")

        # Create edge index
        edge_index = radius_graph(pos, self.max_radius, batch=batch, max_num_neighbors=int(self.num_neighbors))

        # Node embeddings
        node_attr = self.node_embedding(z)

        # Edge attributes
        edge_vec = pos[edge_index[0]] - pos[edge_index[1]]
        edge_length = edge_vec.norm(dim=1)
        edge_sh = self.sh(edge_vec)
        edge_radial = self.radial_basis(edge_length)

        # Apply layers
        h = node_attr
        for layer in self.layers:
            h = layer(h, edge_index, edge_sh, edge_radial, node_attr, batch)

        # Project to scalar features and pool
        h_scalar = self.output_proj(h)
        return global_mean_pool(h_scalar, batch)


# Helper classes for Equiformer
class RadialBasis(torch.nn.Module):
    """Radial basis function expansion."""

    def __init__(self, number_of_basis: int, radial_layers: int, radial_neurons: int, max_radius: float):
        super().__init__()
        self.number_of_basis = number_of_basis
        self.max_radius = max_radius

        # Bessel function frequencies
        self.register_buffer('frequencies', torch.arange(1, number_of_basis + 1, dtype=torch.float32) * torch.pi)

        # Radial MLP
        layers = []
        layers.append(torch.nn.Linear(number_of_basis, radial_neurons))
        for _ in range(radial_layers - 1):
            layers.append(torch.nn.ReLU())
            layers.append(torch.nn.Linear(radial_neurons, radial_neurons))
        layers.append(torch.nn.ReLU())
        layers.append(torch.nn.Linear(radial_neurons, number_of_basis))

        self.radial_net = torch.nn.Sequential(*layers)

    def forward(self, edge_length: torch.Tensor) -> torch.Tensor:
        # Bessel function expansion
        r_expanded = edge_length.unsqueeze(-1) / self.max_radius
        bessel = torch.sin(self.frequencies * r_expanded) / (self.frequencies * r_expanded + 1e-7)

        # Apply radial network
        return self.radial_net(bessel)


class EquiformerLayer(torch.nn.Module):
    """Single Equiformer layer."""

    def __init__(self, irreps_in, irreps_out, irreps_node_attr, number_of_basis: int,
                 radial_layers: int, radial_neurons: int, max_radius: float):
        super().__init__()

        try:
            from e3nn import o3
            from e3nn.nn import FullyConnectedNet, Gate
        except ImportError:
            raise ImportError("Equiformer requires e3nn")

        self.irreps_in = o3.Irreps(irreps_in)
        self.irreps_out = o3.Irreps(irreps_out)
        self.irreps_node_attr = o3.Irreps(irreps_node_attr)

        # Tensor product for message passing
        irreps_tp = o3.Irreps(f"{number_of_basis}x0e")
        self.tp = o3.FullyConnectedTensorProduct(
            irreps_in1=self.irreps_in,
            irreps_in2=irreps_tp,
            irreps_out=self.irreps_out,
            internal_weights=False,
            shared_weights=False
        )

        # Radial network for weights
        self.radial_net = FullyConnectedNet(
            [number_of_basis] + [radial_neurons] * radial_layers + [self.tp.weight_numel],
            torch.nn.ReLU()
        )

        # Gate activation for higher order irreps
        self.gate = Gate(
            irreps_in=self.irreps_out,
            act_scalars={'e': torch.nn.SiLU(), 'o': torch.nn.SiLU()},
            act_gates={'e': torch.nn.SiLU(), 'o': torch.nn.SiLU()}
        )

    def forward(self, x, edge_index, edge_sh, edge_radial, node_attr, batch):
        # Message passing
        src, dst = edge_index

        # Compute messages
        messages = self.tp(x[src], edge_radial, weight=self.radial_net(edge_sh))

        # Aggregate messages
        out = torch_scatter.scatter_sum(messages, dst, dim=0, dim_size=x.size(0))

        # Residual connection and gating
        out = self.gate(out + x)

        return out
