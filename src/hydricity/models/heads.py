import torch
import torch.nn as nn


class BaseHead(nn.Module):
    """Base prediction head."""

    def __init__(self, input_dim: int):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, features: torch.Tensor):
        raise NotImplementedError()


class BaseTaskHead(BaseHead):
    """Predict a single scalar task value."""

    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__(input_dim=input_dim)
        self.head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.head(features)


class MultiTaskHead(BaseHead):
    """Predict multiple properties from fused features."""

    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__(input_dim=input_dim)
        self.hydricity_head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.gibbs_h_head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.gibbs_c_head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, features: torch.Tensor):
        return {
            'hydricity': self.hydricity_head(features).squeeze(-1),
            'gibbs_h': self.gibbs_h_head(features).squeeze(-1),
            'gibbs_c': self.gibbs_c_head(features).squeeze(-1),
        }
