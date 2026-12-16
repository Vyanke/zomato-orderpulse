import json
import pickle
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from orderpulse.config import settings
from orderpulse.core.logging import get_logger
from orderpulse.features.rolling import add_rolling_load_features
from orderpulse.features.temporal import add_temporal_features

logger = get_logger("orderpulse.features.pipeline")

DENSE_FEATURES = [
    "distance_km", "multiple_deliveries", "is_festival", "rider_rating", "rider_age",
    "order_value_inr", "promised_eta_min", "avg_prep_time_min", "kitchen_capacity",
    "rating", "is_cloud_kitchen", "order_hour", "day_of_week", "is_weekend",
    "hour_sin", "hour_cos", "meal_slot", "is_match_window", "kitchen_load_30m",
    "zone_orders_60m", "refund_count_30d", "rider_speed_kmph", "kitchen_load_ratio",
]
CAT_FEATURES = ["restaurant_id", "zone_id", "rider_id", "city", "weather", "traffic_density", "vehicle_type"]


def optimize_memory(df: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    before_bytes = int(df.memory_usage(deep=True).sum())
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_string_dtype(out[col]) or out[col].dtype == "object":
            out[col] = out[col].astype("category")
        elif pd.api.types.is_float_dtype(out[col]):
            out[col] = out[col].astype(np.float32)
        elif pd.api.types.is_integer_dtype(out[col]) and out[col].dtype != np.int8:
            out[col] = pd.to_numeric(out[col], downcast="integer")
    after_bytes = int(out.memory_usage(deep=True).sum())
    return out, before_bytes, after_bytes


class FeaturePipeline:
    def __init__(self, note_dim: int = 32, seed: int = 42) -> None:
        self.note_dim = note_dim
        self.seed = seed
        self.scaler = StandardScaler()
        self.numeric_medians: dict[str, float] = {}
        self.cat_vocabs: dict[str, dict[str, int]] = {}
        self.tfidf = TfidfVectorizer(max_features=256, ngram_range=(1, 2))
        self.svd = TruncatedSVD(n_components=note_dim, random_state=seed)
        self.fitted = False

    def fit(self, df: pd.DataFrame) -> "FeaturePipeline":
        for col in DENSE_FEATURES:
            self.numeric_medians[col] = float(pd.to_numeric(df[col], errors="coerce").median())
        self.scaler.fit(self._extract_dense_raw(df))
        for col in CAT_FEATURES:
            uniques = sorted(df[col].astype(str).unique().tolist())
            self.cat_vocabs[col] = {val: idx + 1 for idx, val in enumerate(uniques)}
        notes = df["kitchen_note"].fillna("").astype(str).tolist()
        tfidf_mat = self.tfidf.fit_transform(notes)
        n_comp = min(self.note_dim, max(1, tfidf_mat.shape[1] - 1))
        if n_comp != self.note_dim:
            self.svd = TruncatedSVD(n_components=n_comp, random_state=self.seed)
        self.svd.fit(tfidf_mat)
        self.fitted = True
        return self

    def _extract_dense_raw(self, df: pd.DataFrame) -> np.ndarray:
        cols = [
            pd.to_numeric(df[c], errors="coerce").fillna(self.numeric_medians.get(c, 0.0)).values.astype(np.float32)
            for c in DENSE_FEATURES
        ]
        return np.column_stack(cols)

    def transform(self, df: pd.DataFrame) -> dict[str, Any]:
        assert self.fitted, "FeaturePipeline must be fitted before transform"
        dense_scaled = self.scaler.transform(self._extract_dense_raw(df)).astype(np.float32)
        cat_indices = {
            c: df[c].astype(str).map(self.cat_vocabs[c]).fillna(0).astype(np.int64).values for c in CAT_FEATURES
        }
        notes = df["kitchen_note"].fillna("").astype(str).tolist()
        note_emb = self.svd.transform(self.tfidf.transform(notes)).astype(np.float32)
        if note_emb.shape[1] < self.note_dim:
            note_emb = np.hstack([note_emb, np.zeros((len(df), self.note_dim - note_emb.shape[1]), dtype=np.float32)])
        return {"dense": dense_scaled, "cats": cat_indices, "note_emb": note_emb}


def run_feature_pipeline() -> pd.DataFrame:
    t0 = time.perf_counter()
    orders = pd.read_parquet(settings.processed_dir / "orders.parquet")
    restaurants = pd.read_parquet(settings.processed_dir / "restaurants.parquet")
    prep_logs = pd.read_parquet(settings.processed_dir / "prep_logs.parquet")
    pings = pd.read_parquet(settings.processed_dir / "rider_pings.parquet")
    tickets = pd.read_parquet(settings.processed_dir / "tickets.parquet")

    df = orders.merge(restaurants, on="restaurant_id", how="left").merge(
        prep_logs[["order_id", "kitchen_note"]], on="order_id", how="left"
    )
    df["kitchen_note"] = df["kitchen_note"].fillna("Standard kitchen flow")
    df = add_temporal_features(df)
    df = add_rolling_load_features(df, tickets=tickets, pings=pings)
    df["kitchen_load_ratio"] = (df["kitchen_load_30m"] / np.maximum(df["kitchen_capacity"], 1)).astype(np.float32)

    df = df.sort_values("order_placed_at").reset_index(drop=True)
    n = len(df)
    split_col = np.array(["test"] * n, dtype=object)
    split_col[: int(n * 0.70)] = "train"
    split_col[int(n * 0.70) : int(n * 0.85)] = "val"
    df["split"] = split_col

    pipe = FeaturePipeline(note_dim=32, seed=settings.seed)
    pipe.fit(df[df["split"] == "train"])

    df_opt, before_b, after_b = optimize_memory(df)
    red_pct = (1.0 - (after_b / max(before_b, 1))) * 100.0
    df_opt.to_parquet(settings.processed_dir / "features.parquet", index=False)

    settings.models_dir.mkdir(parents=True, exist_ok=True)
    with open(settings.models_dir / "feature_pipeline.pkl", "wb") as f:
        pickle.dump(pipe, f)

    stats = {
        "rows": n,
        "train_rows": int((df["split"] == "train").sum()),
        "val_rows": int((df["split"] == "val").sum()),
        "test_rows": int((df["split"] == "test").sum()),
        "breach_rate_pct": round(float(df["sla_breach"].mean() * 100.0), 2),
        "memory_before_mb": round(before_b / (1024 * 1024), 2),
        "memory_after_mb": round(after_b / (1024 * 1024), 2),
        "memory_reduction_pct": round(red_pct, 2),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    with open(settings.processed_dir / "pipeline_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    logger.info(f"Feature pipeline complete: {stats}")
    return df_opt
if __name__ == "__main__":
    run_feature_pipeline()