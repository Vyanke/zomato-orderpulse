"""Vectorized calendar, meal-slot, IPL match-window, and cyclical time features."""

import numpy as np
import pandas as pd


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    ts = pd.to_datetime(out["order_placed_at"])
    hour = ts.dt.hour.astype(np.float32)
    minute = ts.dt.minute.astype(np.float32)
    hour_frac = hour + minute / 60.0

    out["order_hour"] = hour.astype(np.int8)
    out["day_of_week"] = ts.dt.dayofweek.astype(np.int8)
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(np.int8)
    out["hour_sin"] = np.sin(2.0 * np.pi * hour_frac / 24.0).astype(np.float32)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour_frac / 24.0).astype(np.float32)

    conds = [
        hour.between(7, 11),
        hour.between(12, 15),
        hour.between(16, 18),
        hour.between(19, 23),
    ]
    out["meal_slot"] = np.select(conds, [0, 1, 2, 3], default=4).astype(np.int8)
    out["is_match_window"] = ((hour_frac >= 19.5) & (hour_frac <= 23.5)).astype(np.int8)
    return out
