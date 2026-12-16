"""Automated schema and invariant validation checks."""

import pandas as pd

def validate_orders_schema(df: pd.DataFrame) -> None:
    required = {
        "order_id", "customer_id", "restaurant_id", "zone_id", "rider_id",
        "city", "city_type", "order_placed_at", "picked_up_at",
        "restaurant_lat", "restaurant_lon", "drop_lat", "drop_lon",
        "weather", "traffic_density", "vehicle_type", "multiple_deliveries",
        "is_festival", "order_value_inr", "promised_eta_min",
        "actual_delivery_min", "delay_min", "sla_breach",
    }
    missing = required - set(df.columns)
    assert not missing, f"Orders table missing columns: {missing}"
    assert len(df) > 1000, f"Orders table unexpectedly small: {len(df)}"
    assert (df["picked_up_at"] >= df["order_placed_at"]).all(), "Pickup precedes placement"
    assert df["restaurant_lat"].between(6.0, 38.0).all(), "Restaurant lat outside India"
    assert df["restaurant_lon"].between(68.0, 98.0).all(), "Restaurant lon outside India"
    assert (df["order_value_inr"] > 0).all(), "Non-positive order value"
