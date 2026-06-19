import torch
import torch.nn as nn


class BaseFusion(nn.Module):
    """Base fusion module for hydride/cation embeddings."""

    def __init__(self, output_dim: int):
        super().__init__()
        self.output_dim = output_dim

    def forward(self, h_h: torch.Tensor, h_c: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError()


class ConcatFusion(BaseFusion):
    """Simple concatenation-based fusion module."""

    def __init__(self, hidden_dim: int):
        super().__init__(output_dim=hidden_dim * 4)
        self.hidden_dim = hidden_dim

    def forward(self, h_h: torch.Tensor, h_c: torch.Tensor) -> torch.Tensor:
        diff = h_c - h_h
        return torch.cat([h_h, h_c, diff, diff.abs()], dim=-1)


class CrossAttentionFusion(BaseFusion):
    """Cross-attention fusion module for paired embeddings."""

    def __init__(self, hidden_dim: int, num_heads: int = 4):
        super().__init__(output_dim=hidden_dim * 4)
        self.hidden_dim = hidden_dim
        self.mha = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim * 4),
            nn.SiLU(),
            nn.Linear(hidden_dim * 4, hidden_dim * 4)
        )

    def forward(self, h_h: torch.Tensor, h_c: torch.Tensor) -> torch.Tensor:
        # Pair-level cross attention between hydride and cation graph embeddings.
        stacked = torch.stack([h_h, h_c], dim=1)
        attended, _ = self.mha(stacked, stacked, stacked)
        h_h_attn, h_c_attn = attended[:, 0, :], attended[:, 1, :]
        diff = h_c - h_h
        fused = torch.cat([h_h, h_c, h_h_attn, h_c_attn], dim=-1)
        return self.proj(fused)
