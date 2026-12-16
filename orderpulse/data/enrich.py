import numpy as np
import pandas as pd
from orderpulse.config import settings
from orderpulse.core.logging import get_logger
from orderpulse.data.loaders import load_orders_base
from orderpulse.data.validation import validate_orders_schema
from orderpulse.features.geo import haversine_km

logger = get_logger("orderpulse.data.enrich")

CITY_CODE_MAP = {"Bengaluru": "BLR", "Mumbai": "MUM", "Delhi NCR": "DEL", "Hyderabad": "HYD", "Pune": "PUN", "Chennai": "CHN", "Kolkata": "KOL", "Jaipur": "JAI"}
CITY_COORDS = {"Bengaluru": (12.9716, 77.5946), "Mumbai": (19.0760, 72.8777), "Delhi NCR": (28.6139, 77.2090), "Hyderabad": (17.3850, 78.4867), "Pune": (18.5204, 73.8567), "Chennai": (13.0827, 80.2707), "Kolkata": (22.5726, 88.3639), "Jaipur": (26.9124, 75.7873)}
KITCHEN_NOTES = ["Order received, on schedule", "Fresh batch started", "Biryani batch delayed, 2 party orders ahead", "gas khatam, 10 min extra lagega", "Heavy rain outside, extra sealed", "Tandoor rush hour, 8 min extra prep", "Bulk corporate order ahead"]
TICKET_TEMPLATES = [
    ("late_delivery", "bhai {delay} min ho gaye, order kab aayega??"),
    ("late_delivery", "Order is {delay} mins late and rider is stuck."),
    ("cold_food", "bhai {delay} min ho gaye, khana thanda aaya, refund chahiye"),
    ("cold_food", "Food arrived cold after {delay} min delay. Want credit."),
    ("spillage", "Gravy spilled inside the bag, packaging damaged."),
    ("missing_item", "Garlic naan and raita missing from my order."),
    ("wrong_order", "Received veg biryani instead of chicken biryani!"),
    ("refund_abuse", "Order late hai, full ₹2000 refund karo turant."),
]


def _build_synthetic_orders_base(n_rows: int = 45_593, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cities = list(CITY_COORDS.keys())
    city_arr = rng.choice(cities, size=n_rows, p=[0.24, 0.20, 0.18, 0.12, 0.09, 0.07, 0.06, 0.04])
    rest_cluster = rng.integers(0, 1200, size=n_rows)
    r_lat = np.array([CITY_COORDS[c][0] for c in city_arr]) + rng.normal(0, 0.06, size=1200)[rest_cluster]
    r_lon = np.array([CITY_COORDS[c][1] for c in city_arr]) + rng.normal(0, 0.06, size=1200)[rest_cluster]
    d_lat, d_lon = r_lat + rng.normal(0, 0.025, size=n_rows), r_lon + rng.normal(0, 0.025, size=n_rows)
    r_lat = np.where(rng.random(n_rows) < 0.005, -r_lat, r_lat)

    order_dates = rng.choice(pd.date_range("2024-06-01", "2024-09-30", freq="D"), size=n_rows)
    hp = np.array([2, 2, 3, 5, 9, 10, 7, 4, 3, 4, 6, 11, 14, 12, 5, 3], dtype=float)
    placed_ts = pd.to_datetime(order_dates) + pd.to_timedelta(rng.choice(np.arange(8, 24), size=n_rows, p=hp / hp.sum()), unit="h") + pd.to_timedelta(rng.integers(0, 60, size=n_rows), unit="m")
    picked_ts = placed_ts + pd.to_timedelta(rng.integers(8, 22, size=n_rows), unit="m")

    weathers = rng.choice(["Sunny", "Cloudy", "Windy", "Fog", "Stormy", "Sandstorms"], size=n_rows, p=[0.30, 0.22, 0.14, 0.12, 0.15, 0.07])
    traffics = rng.choice(["Low", "Medium", "High", "Jam"], size=n_rows, p=[0.25, 0.32, 0.25, 0.18])
    vehicles = rng.choice(["motorcycle", "scooter", "electric_scooter", "bicycle"], size=n_rows, p=[0.55, 0.30, 0.10, 0.05])
    city_types = rng.choice(["Metropolitian", "Urban", "Semi-Urban"], size=n_rows, p=[0.72, 0.22, 0.06])
    festivals = rng.choice(["No", "Yes"], size=n_rows, p=[0.91, 0.09])
    multi_del = rng.choice([0, 1, 2, 3], size=n_rows, p=[0.52, 0.34, 0.11, 0.03])

    dist_km = haversine_km(np.abs(r_lat), np.abs(r_lon), np.abs(d_lat), np.abs(d_lon))
    w_pen = np.select([weathers == "Stormy", weathers == "Fog", weathers == "Sandstorms"], [9.5, 5.5, 4.5], default=1.5)
    t_pen = np.select([traffics == "Jam", traffics == "High", traffics == "Medium"], [10.0, 5.5, 2.0], default=0.0)
    rider_ratings = np.round(np.clip(rng.normal(4.65, 0.32, size=n_rows), 2.5, 5.0), 1)
    actual_min = np.round(10.0 + 2.7 * dist_km + w_pen + t_pen + np.where(festivals == "Yes", 8.5, 0.0) + 2.5 * multi_del - 1.8 * (rider_ratings - 4.5) + rng.normal(0, 2.3, size=n_rows)).clip(12, 95).astype(int)

    return pd.DataFrame({
        "ID": [f"0x{i:06x}" for i in range(n_rows)],
        "Delivery_person_ID": [f"{CITY_CODE_MAP[c]}RES{rng.integers(1, 220):03d}DEL{rng.integers(1, 4):02d}" for c in city_arr],
        "Delivery_person_Age": rng.integers(20, 40, size=n_rows).astype(str),
        "Delivery_person_Ratings": rider_ratings.astype(str),
        "Restaurant_latitude": np.round(r_lat, 6).astype(str), "Restaurant_longitude": np.round(r_lon, 6).astype(str),
        "Delivery_location_latitude": np.round(d_lat, 6).astype(str), "Delivery_location_longitude": np.round(d_lon, 6).astype(str),
        "Order_Date": placed_ts.strftime("%d-%m-%Y"), "Time_Orderd": placed_ts.strftime("%H:%M:%S"), "Time_Order_picked": picked_ts.strftime("%H:%M:%S"),
        "Weatherconditions": [f"conditions {w}" for w in weathers], "Road_traffic_density": traffics,
        "Vehicle_condition": rng.integers(0, 3, size=n_rows).astype(str), "Type_of_order": rng.choice(["Snack", "Meal", "Drinks", "Buffet"], size=n_rows).astype(str),
        "Type_of_vehicle": vehicles, "multiple_deliveries": multi_del.astype(str), "Festival": festivals,
        "City": city_types, "Time_taken(min)": [f"(min) {t}" for t in actual_min],
    })


def build_all_tables(seed: int = 42) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    settings.raw_orders_path.parent.mkdir(parents=True, exist_ok=True)
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    raw = load_orders_base(settings.raw_orders_path) if settings.raw_orders_path.exists() else _build_synthetic_orders_base(45_593, seed)
    if not settings.raw_orders_path.exists():
        raw.to_csv(settings.raw_orders_path, index=False)

    df = raw.copy()
    df["rider_id"] = df["Delivery_person_ID"].fillna("RDR-UNK").astype(str)
    df["city_code"] = df["rider_id"].str[:3].where(df["rider_id"].str[:3].isin(CITY_CODE_MAP.values()), "BLR")
    df["city"] = df["city_code"].map({v: k for k, v in CITY_CODE_MAP.items()}).fillna("Bengaluru")
    df["city_type"] = df["City"].fillna("Metropolitan").replace({"Metropolitian": "Metropolitan"})
    df["weather"] = df["Weatherconditions"].fillna("Sunny").str.replace("conditions ", "", regex=False).str.strip()
    df["traffic_density"] = df["Road_traffic_density"].fillna("Medium").str.strip()
    df["vehicle_type"] = df["Type_of_vehicle"].fillna("motorcycle").str.strip()
    df["multiple_deliveries"] = pd.to_numeric(df["multiple_deliveries"], errors="coerce").fillna(0).clip(0, 3).astype(np.int8)
    df["is_festival"] = df["Festival"].fillna("No").str.lower().eq("yes")

    for col in ["Restaurant_latitude", "Restaurant_longitude", "Delivery_location_latitude", "Delivery_location_longitude"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").abs()
    df = df[df["Restaurant_latitude"].between(6.0, 38.0) & df["Restaurant_longitude"].between(68.0, 98.0) & df["Delivery_location_latitude"].between(6.0, 38.0) & df["Delivery_location_longitude"].between(68.0, 98.0)].copy()
    df["restaurant_lat"], df["restaurant_lon"] = df["Restaurant_latitude"].astype(np.float32), df["Restaurant_longitude"].astype(np.float32)
    df["drop_lat"], df["drop_lon"] = df["Delivery_location_latitude"].astype(np.float32), df["Delivery_location_longitude"].astype(np.float32)

    df = df.dropna(subset=["Order_Date", "Time_Orderd", "Time_Order_picked"]).copy()
    placed = pd.to_datetime(df["Order_Date"] + " " + df["Time_Orderd"], format="%d-%m-%Y %H:%M:%S", errors="coerce")
    picked = pd.to_datetime(df["Order_Date"] + " " + df["Time_Order_picked"], format="%d-%m-%Y %H:%M:%S", errors="coerce")
    valid_ts = placed.notna() & picked.notna()
    df, placed, picked = df[valid_ts].copy(), placed[valid_ts], picked[valid_ts]
    df["order_placed_at"], df["picked_up_at"] = placed, picked.where(picked >= placed, picked + pd.Timedelta(days=1))
    df["actual_delivery_min"] = df["Time_taken(min)"].str.replace("(min) ", "", regex=False).astype(float).astype(np.int16)
    df["rider_rating"] = pd.to_numeric(df["Delivery_person_Ratings"], errors="coerce").fillna(4.6).astype(np.float32)
    df["rider_age"] = pd.to_numeric(df["Delivery_person_Age"], errors="coerce").fillna(28).astype(np.int16)
    df = df.sort_values("order_placed_at").reset_index(drop=True)

    rest_codes, _ = pd.factorize(df["city_code"] + "_" + df["restaurant_lat"].round(3).astype(str) + "_" + df["restaurant_lon"].round(3).astype(str))
    df["restaurant_id"] = [f"RST-{c}-{code:05d}" for c, code in zip(df["city_code"], rest_codes)]
    zone_codes, _ = pd.factorize(df["city_code"] + "_" + df["restaurant_lat"].round(2).astype(str) + "_" + df["restaurant_lon"].round(2).astype(str))
    df["zone_id"] = [f"{c}-ZONE-{code:03d}" for c, code in zip(df["city_code"], zone_codes)]
    df["customer_id"] = [f"CUS-{n}" for n in rng.integers(10_000_000, 10_009_000, size=len(df))]
    df["order_id"] = [f"ZMT-{c}-{d}-{s:06d}" for c, d, s in zip(df["city_code"], df["order_placed_at"].dt.strftime("%Y%m%d"), np.arange(100_000, 100_000 + len(df)) % 1_000_000)]

    df["distance_km"] = haversine_km(df["restaurant_lat"].values, df["restaurant_lon"].values, df["drop_lat"].values, df["drop_lon"].values)
    city_base = np.select([df["city_type"] == "Metropolitan", df["city_type"] == "Urban"], [10.0, 12.0], default=16.0)
    df["promised_eta_min"] = np.round(8.0 + 2.6 * df["distance_km"] + city_base).clip(20, 55).astype(np.int16)
    df["delay_min"] = (df["actual_delivery_min"] - df["promised_eta_min"]).astype(np.float32)
    df["sla_breach"] = (df["delay_min"] > settings.sla_breach_threshold_min).astype(np.int8)
    df["order_value_inr"] = np.round(np.clip(rng.lognormal(mean=5.94, sigma=0.55, size=len(df)), 120.0, 4500.0), 0).astype(np.float32)
    orders_df = df[["order_id", "customer_id", "restaurant_id", "zone_id", "rider_id", "city", "city_type", "order_placed_at", "picked_up_at", "restaurant_lat", "restaurant_lon", "drop_lat", "drop_lon", "distance_km", "weather", "traffic_density", "vehicle_type", "multiple_deliveries", "is_festival", "rider_rating", "rider_age", "order_value_inr", "promised_eta_min", "actual_delivery_min", "delay_min", "sla_breach"]].copy()
    validate_orders_schema(orders_df)
    unique_rests = orders_df[["restaurant_id"]].drop_duplicates().reset_index(drop=True)
    restaurants_df = pd.DataFrame({"restaurant_id": unique_rests["restaurant_id"], "cuisine_primary": rng.choice(["North Indian", "Biryani", "South Indian", "Chinese", "Pizza", "Desserts"], size=len(unique_rests)), "avg_prep_time_min": np.round(rng.uniform(10.0, 24.0, size=len(unique_rests)), 1).astype(np.float32), "kitchen_capacity": rng.integers(4, 18, size=len(unique_rests)).astype(np.int16), "rating": np.round(rng.uniform(3.4, 4.9, size=len(unique_rests)), 1).astype(np.float32), "is_cloud_kitchen": rng.random(len(unique_rests)) < 0.28})
    prep_dur = (orders_df["picked_up_at"] - orders_df["order_placed_at"]).dt.total_seconds() / 60.0
    prep_logs_df = pd.DataFrame({"order_id": orders_df["order_id"], "accepted_at": orders_df["order_placed_at"] + pd.to_timedelta(rng.uniform(0.5, 3.0, size=len(orders_df)), unit="m"), "food_ready_at": (orders_df["picked_up_at"] - pd.to_timedelta(rng.uniform(1.0, 6.0, size=len(orders_df)), unit="m")).mask(rng.random(len(orders_df)) < 0.03), "kitchen_note": np.where(prep_dur > 16.0, rng.choice(KITCHEN_NOTES[2:], size=len(orders_df)), rng.choice(KITCHEN_NOTES[:2], size=len(orders_df)))})
    pings_frames = [pd.DataFrame({"order_id": orders_df["order_id"], "rider_id": orders_df["rider_id"], "ping_ts": orders_df["picked_up_at"] + pd.to_timedelta(orders_df["actual_delivery_min"] * f * 0.6, unit="m"), "lat": orders_df["restaurant_lat"] + f * (orders_df["drop_lat"] - orders_df["restaurant_lat"]), "lon": orders_df["restaurant_lon"] + f * (orders_df["drop_lon"] - orders_df["restaurant_lon"]), "speed_kmph": np.clip((orders_df["distance_km"] / np.maximum(orders_df["actual_delivery_min"] / 60.0, 0.1)) + rng.normal(0, 3.0, len(orders_df)), 5.0, 80.0).astype(np.float32)}) for f in [0.25, 0.55, 0.85]]
    rider_pings_df = pd.concat(pings_frames, ignore_index=True).sort_values("ping_ts").reset_index(drop=True)
    prob_tix = np.clip((1.0 / (1.0 + np.exp(-(orders_df["delay_min"].values - 12.0) / 5.0))) * np.where(orders_df["weather"].values == "Stormy", 1.6, 1.0) * 0.35, 0.01, 0.85)
    tix_orders = orders_df[rng.random(len(orders_df)) < prob_tix].head(6200).copy().reset_index(drop=True)
    tmpl_idx = rng.integers(0, len(TICKET_TEMPLATES), size=len(tix_orders))
    intents = [TICKET_TEMPLATES[i][0] for i in tmpl_idx]
    is_gold = rng.random(len(tix_orders)) < 0.28
    resolutions = np.where(np.array(intents) == "refund_abuse", "escalated", np.where(tix_orders["delay_min"].values > 15, "credit", "apology"))
    credits = np.where(resolutions == "credit", np.minimum(np.where(is_gold, 250.0, 150.0), np.round(tix_orders["order_value_inr"].values * 0.20)), 0.0).astype(np.float32)
    csat_raw = rng.choice([1, 2, 3, 4, 5], size=len(tix_orders), p=[0.10, 0.15, 0.25, 0.30, 0.20]).astype(float)
    csat_raw[rng.random(len(tix_orders)) < 0.40] = np.nan
    tickets_df = pd.DataFrame({"ticket_id": [f"TKT-{10_000_000 + i}" for i in range(len(tix_orders))], "order_id": tix_orders["order_id"], "customer_id": tix_orders["customer_id"], "is_gold_member": is_gold, "created_at": tix_orders["order_placed_at"] + pd.to_timedelta(tix_orders["actual_delivery_min"] + 5, unit="m"), "message": [TICKET_TEMPLATES[i][1].format(delay=max(12, int(abs(d)))) for i, d in zip(tmpl_idx, tix_orders["delay_min"])], "intent": intents, "resolution": resolutions, "credit_inr": credits, "csat": pd.Series(csat_raw, dtype="Int8")})
    orders_df.to_parquet(settings.processed_dir / "orders.parquet", index=False)
    restaurants_df.to_parquet(settings.processed_dir / "restaurants.parquet", index=False)
    prep_logs_df.to_parquet(settings.processed_dir / "prep_logs.parquet", index=False)
    rider_pings_df.to_parquet(settings.processed_dir / "rider_pings.parquet", index=False)
    tickets_df.to_parquet(settings.processed_dir / "tickets.parquet", index=False)
    logger.info(f"Built tables: orders={len(orders_df):,}, restaurants={len(restaurants_df):,}, tickets={len(tickets_df):,}")
    return {"orders": orders_df, "restaurants": restaurants_df, "prep_logs": prep_logs_df, "rider_pings": rider_pings_df, "tickets": tickets_df}

if __name__ == "__main__":
    build_all_tables(seed=settings.seed)
