"""Leak-free rolling time windows and merge_asof rider telemetry features."""

import numpy as np
import pandas as pd

def add_rolling_load_features(
    orders: pd.DataFrame, tickets: pd.DataFrame, pings: pd.DataFrame
) -> pd.DataFrame:
    df = orders.copy()
    df["order_placed_at"] = pd.to_datetime(df["order_placed_at"]).astype("datetime64[ns]")
    df = df.sort_values("order_placed_at").reset_index(drop=True)
    rest_idx = df.set_index("order_placed_at")

    k_load = (
        rest_idx.groupby("restaurant_id", observed=True)["order_id"]
        .rolling("30min", closed="left")
        .count()
        .reset_index()
        .rename(columns={"order_id": "kitchen_load_30m"})
        .drop_duplicates(subset=["restaurant_id", "order_placed_at"], keep="last")
    )
    df = df.merge(k_load, on=["restaurant_id", "order_placed_at"], how="left")
    df["kitchen_load_30m"] = df["kitchen_load_30m"].fillna(0.0).astype(np.float32)

    z_load = (
        rest_idx.groupby("zone_id", observed=True)["order_id"]
        .rolling("60min", closed="left")
        .count()
        .reset_index()
        .rename(columns={"order_id": "zone_orders_60m"})
        .drop_duplicates(subset=["zone_id", "order_placed_at"], keep="last")
    )
    df = df.merge(z_load, on=["zone_id", "order_placed_at"], how="left")
    df["zone_orders_60m"] = df["zone_orders_60m"].fillna(0.0).astype(np.float32)

    if len(tickets) > 0:
        comp_tix = tickets[tickets["resolution"].isin(["credit", "refund"])][
            ["customer_id", "created_at", "ticket_id"]
        ].copy()
        comp_tix["created_at"] = pd.to_datetime(comp_tix["created_at"]).astype("datetime64[ns]")
        comp_tix = comp_tix.sort_values("created_at")
        c_cnt = (
            comp_tix.set_index("created_at")
            .groupby("customer_id")["ticket_id"]
            .rolling("30D")
            .count()
            .reset_index()
            .rename(columns={"ticket_id": "refund_count_30d", "created_at": "asof_ts"})
            .sort_values("asof_ts")
        )
        c_cnt["asof_ts"] = pd.to_datetime(c_cnt["asof_ts"]).astype("datetime64[ns]")
        df = pd.merge_asof(
            df.sort_values("order_placed_at"),
            c_cnt,
            left_on="order_placed_at",
            right_on="asof_ts",
            by="customer_id",
            direction="backward",
            allow_exact_matches=False,
        ).drop(columns=["asof_ts"], errors="ignore")
    else:
        df["refund_count_30d"] = 0
    df["refund_count_30d"] = df["refund_count_30d"].fillna(0).astype(np.int16)

    if len(pings) > 0:
        p_sorted = pings[["rider_id", "ping_ts", "speed_kmph"]].copy()
        p_sorted["ping_ts"] = pd.to_datetime(p_sorted["ping_ts"]).astype("datetime64[ns]")
        p_sorted["rider_id"] = p_sorted["rider_id"].astype(str)
        p_sorted = p_sorted.sort_values("ping_ts")
        df["rider_id_str"] = df["rider_id"].astype(str)
        df = pd.merge_asof(
            df.sort_values("order_placed_at"),
            p_sorted,
            left_on="order_placed_at",
            right_on="ping_ts",
            left_by="rider_id_str",
            right_by="rider_id",
            direction="backward",
            allow_exact_matches=False,
        ).drop(columns=["ping_ts", "rider_id_str", "rider_id_y"], errors="ignore")
        if "rider_id_x" in df.columns:
            df = df.rename(columns={"rider_id_x": "rider_id"})
    else:
        df["speed_kmph"] = 22.0

    df["rider_speed_kmph"] = df["speed_kmph"].fillna(22.0).astype(np.float32)
    return df.drop(columns=["speed_kmph"], errors="ignore").sort_values("order_placed_at").reset_index(drop=True)

