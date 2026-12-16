"""PyTorch Dataset returning dense tensors, categorical index dicts, note embeddings & dual targets."""

import numpy as np
import torch
from torch.utils.data import Dataset
from orderpulse.features.pipeline import CAT_FEATURES

class OrderPulseDataset(Dataset[tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        dense: np.ndarray,
        cats: dict[str, np.ndarray],
        note_emb: np.ndarray,
        delay_target: np.ndarray,
        breach_target: np.ndarray,
    ) -> None:
        self.dense = torch.tensor(dense, dtype=torch.float32)
        self.cats = {col: torch.tensor(cats[col], dtype=torch.long) for col in CAT_FEATURES}
        self.note_emb = torch.tensor(note_emb, dtype=torch.float32)
        self.delay = torch.tensor(delay_target, dtype=torch.float32)
        self.breach = torch.tensor(breach_target, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.dense)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
        cat_row = {col: self.cats[col][idx] for col in CAT_FEATURES}
        return self.dense[idx], cat_row, self.note_emb[idx], self.delay[idx], self.breach[idx]
