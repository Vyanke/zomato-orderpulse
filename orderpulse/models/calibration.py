"""Post-hoc Temperature Scaling probability calibration and Expected Calibration Error (ECE)."""

import numpy as np
import torch
import torch.nn as nn

def compute_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(probs))
    for i in range(n_bins):
        mask = (probs >= bins[i]) & (probs < bins[i + 1] if i < n_bins - 1 else probs <= bins[i + 1])
        if np.any(mask):
            bin_acc = float(targets[mask].mean())
            bin_conf = float(probs[mask].mean())
            ece += (mask.sum() / n) * abs(bin_acc - bin_conf)
    return float(ece)

class TemperatureScaler(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1) * 1.0)

    def fit(self, val_logits: np.ndarray, val_targets: np.ndarray) -> "TemperatureScaler":
        logits_t = torch.tensor(val_logits, dtype=torch.float32)
        targets_t = torch.tensor(val_targets, dtype=torch.float32)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.LBFGS([self.temperature], lr=0.05, max_iter=60)

        def _closure() -> torch.Tensor:
            optimizer.zero_grad()
            temp = torch.clamp(self.temperature, min=0.05, max=10.0)
            loss = criterion(logits_t / temp, targets_t)
            loss.backward()
            return loss

        optimizer.step(_closure)
        with torch.no_grad():
            self.temperature.clamp_(min=0.05, max=10.0)
        return self

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        t = float(self.temperature.detach().item())
        scaled = np.clip(logits / max(t, 0.05), -30.0, 30.0)
        return (1.0 / (1.0 + np.exp(-scaled))).astype(np.float32)
