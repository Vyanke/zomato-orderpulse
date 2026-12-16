"""Multi-task OrderPulseNet with entity embeddings, residual MLP blocks & dual heads."""

import torch
import torch.nn as nn
from orderpulse.features.pipeline import CAT_FEATURES

class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.20) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)

class OrderPulseNet(nn.Module):
    def __init__(
        self,
        dense_dim: int,
        cat_cardinalities: dict[str, int],
        note_dim: int = 32,
        hidden_dim: int = 192,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.embeddings = nn.ModuleDict()
        emb_total_dim = 0
        for col in CAT_FEATURES:
            num_classes = cat_cardinalities[col] + 1
            emb_dim = min(32, max(4, (num_classes + 1) // 2))
            self.embeddings[col] = nn.Embedding(num_classes, emb_dim, padding_idx=0)
            emb_total_dim += emb_dim

        self.note_proj = nn.Sequential(nn.Linear(note_dim, 16), nn.SiLU())
        in_dim = dense_dim + emb_total_dim + 16

        self.input_proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        self.res1 = ResidualBlock(hidden_dim, dropout=dropout)
        self.res2 = ResidualBlock(hidden_dim, dropout=dropout)

        self.delay_head = nn.Linear(hidden_dim, 1)
        self.breach_head = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        dense: torch.Tensor,
        cats: dict[str, torch.Tensor],
        note_emb: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        emb_list = [self.embeddings[col](cats[col]) for col in CAT_FEATURES]
        n_feat = self.note_proj(note_emb)
        x = torch.cat([dense, *emb_list, n_feat], dim=-1)
        h = self.input_proj(x)
        h = self.res1(h)
        h = self.res2(h)
        delay_pred = self.delay_head(h).squeeze(-1)
        breach_logit = self.breach_head(h).squeeze(-1)
        return delay_pred, breach_logit
