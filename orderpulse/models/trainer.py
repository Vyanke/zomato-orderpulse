"""Trains OrderPulseNet, calibrates probabilities via TemperatureScaler, and benchmarks baselines."""

import json
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.metrics import average_precision_score, brier_score_loss, mean_absolute_error, mean_squared_error, roc_auc_score

from orderpulse.config import settings
from orderpulse.core.logging import get_logger
from orderpulse.features.pipeline import CAT_FEATURES, FeaturePipeline
from orderpulse.models.calibration import TemperatureScaler, compute_ece
from orderpulse.models.dataset import OrderPulseDataset
from orderpulse.models.network import OrderPulseNet

logger = get_logger("orderpulse.models.trainer")

def _eval_loader(model: OrderPulseNet, loader: DataLoader) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    d_preds, b_logits, d_true, b_true = [], [], [], []
    with torch.no_grad():
        for dense, cats, note_emb, dy, by in loader:
            dp, bl = model(dense, cats, note_emb)
            d_preds.append(dp.numpy())
            b_logits.append(bl.numpy())
            d_true.append(dy.numpy())
            b_true.append(by.numpy())
    return np.concatenate(d_preds), np.concatenate(b_logits), np.concatenate(d_true), np.concatenate(b_true)

def train_all_models() -> dict[str, object]:
    torch.manual_seed(settings.seed)
    np.random.seed(settings.seed)

    df = pd.read_parquet(settings.processed_dir / "features.parquet")
    with open(settings.models_dir / "feature_pipeline.pkl", "rb") as f:
        pipe: FeaturePipeline = pickle.load(f)

    tr_df = df[df["split"] == "train"].reset_index(drop=True)
    va_df = df[df["split"] == "val"].reset_index(drop=True)
    te_df = df[df["split"] == "test"].reset_index(drop=True)

    tr_x = pipe.transform(tr_df)
    va_x = pipe.transform(va_df)
    te_x = pipe.transform(te_df)

    tr_ds = OrderPulseDataset(tr_x["dense"], tr_x["cats"], tr_x["note_emb"], tr_df["delay_min"].values, tr_df["sla_breach"].values)
    va_ds = OrderPulseDataset(va_x["dense"], va_x["cats"], va_x["note_emb"], va_df["delay_min"].values, va_df["sla_breach"].values)
    te_ds = OrderPulseDataset(te_x["dense"], te_x["cats"], te_x["note_emb"], te_df["delay_min"].values, te_df["sla_breach"].values)

    tr_loader = DataLoader(tr_ds, batch_size=256, shuffle=True)
    va_loader = DataLoader(va_ds, batch_size=512, shuffle=False)
    te_loader = DataLoader(te_ds, batch_size=512, shuffle=False)

    cat_cards = {col: len(pipe.cat_vocabs[col]) for col in CAT_FEATURES}
    model = OrderPulseNet(dense_dim=tr_x["dense"].shape[1], cat_cardinalities=cat_cards, note_dim=32, hidden_dim=192, dropout=0.20)

    pos_rate = float(tr_df["sla_breach"].mean())
    pos_weight = torch.tensor([(1.0 - pos_rate) / max(pos_rate, 0.01)], dtype=torch.float32)
    reg_crit = nn.SmoothL1Loss(beta=2.0)
    cls_crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    epochs = 18
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_loss = float("inf")
    best_state = None
    wait = 0
    for ep in range(1, epochs + 1):
        model.train()
        for dense, cats, note_emb, dy, by in tr_loader:
            optimizer.zero_grad()
            dp, bl = model(dense, cats, note_emb)
            loss = 0.25 * reg_crit(dp, dy) + 1.0 * cls_crit(bl, by)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        scheduler.step()

        va_dp, va_bl, va_dy, va_by = _eval_loader(model, va_loader)
        va_loss = float(0.25 * reg_crit(torch.tensor(va_dp), torch.tensor(va_dy)) + cls_crit(torch.tensor(va_bl), torch.tensor(va_by)))
        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= 4:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Temperature scaling on validation logits
    _, va_logits, _, va_y = _eval_loader(model, va_loader)
    scaler = TemperatureScaler().fit(va_logits, va_y)

    te_delay_pred, te_logits, te_delay_true, te_breach_true = _eval_loader(model, te_loader)
    raw_probs = 1.0 / (1.0 + np.exp(-np.clip(te_logits, -30.0, 30.0)))
    cal_probs = scaler.predict_proba(te_logits)

    # Baseline 1: Heuristic distance + traffic rule
    heur_delay = (te_df["distance_km"].values * 1.1 + np.where(te_df["traffic_density"].isin(["High", "Jam"]), 6.0, 0.0) - 4.0).astype(np.float32)
    heur_prob = np.clip(1.0 / (1.0 + np.exp(-(heur_delay - 10.0) / 4.0)), 0.01, 0.99)

    # Baseline 2: LightGBM tabular baseline
    X_tr_tab = np.hstack([tr_x["dense"], tr_x["note_emb"]])
    X_te_tab = np.hstack([te_x["dense"], te_x["note_emb"]])
    lgb_reg = LGBMRegressor(n_estimators=200, learning_rate=0.05, random_state=settings.seed, verbose=-1)
    lgb_cls = LGBMClassifier(n_estimators=200, learning_rate=0.05, class_weight="balanced", random_state=settings.seed, verbose=-1)
    lgb_reg.fit(X_tr_tab, tr_df["delay_min"].values)
    lgb_cls.fit(X_tr_tab, tr_df["sla_breach"].values)
    lgb_delay = lgb_reg.predict(X_te_tab)
    lgb_prob = lgb_cls.predict_proba(X_te_tab)[:, 1]

    benchmarks = [
        {
            "model": "Heuristic Rule Baseline",
            "mae_min": round(float(mean_absolute_error(te_delay_true, heur_delay)), 3),
            "rmse_min": round(float(np.sqrt(mean_squared_error(te_delay_true, heur_delay))), 3),
            "roc_auc": round(float(roc_auc_score(te_breach_true, heur_prob)), 4),
            "pr_auc": round(float(average_precision_score(te_breach_true, heur_prob)), 4),
            "brier": round(float(brier_score_loss(te_breach_true, heur_prob)), 4),
            "ece": round(compute_ece(heur_prob, te_breach_true), 4),
        },
        {
            "model": "LightGBM Baseline",
            "mae_min": round(float(mean_absolute_error(te_delay_true, lgb_delay)), 3),
            "rmse_min": round(float(np.sqrt(mean_squared_error(te_delay_true, lgb_delay))), 3),
            "roc_auc": round(float(roc_auc_score(te_breach_true, lgb_prob)), 4),
            "pr_auc": round(float(average_precision_score(te_breach_true, lgb_prob)), 4),
            "brier": round(float(brier_score_loss(te_breach_true, lgb_prob)), 4),
            "ece": round(compute_ece(lgb_prob, te_breach_true), 4),
        },
        {
            "model": "OrderPulseNet (Calibrated PyTorch)",
            "mae_min": round(float(mean_absolute_error(te_delay_true, te_delay_pred)), 3),
            "rmse_min": round(float(np.sqrt(mean_squared_error(te_delay_true, te_delay_pred))), 3),
            "roc_auc": round(float(roc_auc_score(te_breach_true, cal_probs)), 4),
            "pr_auc": round(float(average_precision_score(te_breach_true, cal_probs)), 4),
            "brier": round(float(brier_score_loss(te_breach_true, cal_probs)), 4),
            "ece": round(compute_ece(cal_probs, te_breach_true), 4),
        },
    ]

    torch.save(
        {
            "state_dict": model.state_dict(),
            "dense_dim": int(tr_x["dense"].shape[1]),
            "cat_cardinalities": cat_cards,
            "note_dim": 32,
            "hidden_dim": 192,
            "model_version": "orderpulse-net-v1.0.0",
        },
        settings.models_dir / "orderpulse_net.pt",
    )
    with open(settings.models_dir / "calibrator.pkl", "wb") as f:
        pickle.dump(scaler, f)
    with open(settings.models_dir / "lgbm_baseline.pkl", "wb") as f:
        pickle.dump({"reg": lgb_reg, "cls": lgb_cls}, f)

    summary = {
        "temperature": round(float(scaler.temperature.item()), 4),
        "uncalibrated_ece": round(compute_ece(raw_probs, te_breach_true), 4),
        "calibrated_ece": round(compute_ece(cal_probs, te_breach_true), 4),
        "benchmarks": benchmarks,
    }
    with open(settings.models_dir / "model_benchmarks.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Save test predictions for evaluation plots
    np.savez_compressed(
        settings.processed_dir / "test_predictions.npz",
        delay_true=te_delay_true,
        delay_pred=te_delay_pred,
        breach_true=te_breach_true,
        raw_prob=raw_probs,
        cal_prob=cal_probs,
        lgb_prob=lgb_prob,
    )

    logger.info(f"Training complete | Temp={summary['temperature']} | Calibrated ECE={summary['calibrated_ece']}")
    print("\n=== OrderPulse Model Benchmarks (Chronological Test Split) ===")
    print(pd.DataFrame(benchmarks).to_string(index=False))
    return summary

if __name__ == "__main__":
    train_all_models()
