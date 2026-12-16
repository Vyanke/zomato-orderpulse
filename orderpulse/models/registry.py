"""Model registry implementing Predictor protocol with <50ms async inference."""

import pickle
import time
import pandas as pd
import torch

from orderpulse.config import settings
from orderpulse.core.decorators import log_execution_latency
from orderpulse.core.protocols import OrderFeatures, RiskPrediction
from orderpulse.features.pipeline import CAT_FEATURES, FeaturePipeline
from orderpulse.features.temporal import add_temporal_features
from orderpulse.models.calibration import TemperatureScaler
from orderpulse.models.network import OrderPulseNet

class OrderPulsePredictor:
    def __init__(self) -> None:
        with open(settings.models_dir / "feature_pipeline.pkl", "rb") as f:
            self.pipe: FeaturePipeline = pickle.load(f)
        with open(settings.models_dir / "calibrator.pkl", "rb") as f:
            self.calibrator: TemperatureScaler = pickle.load(f)

        ckpt = torch.load(settings.models_dir / "orderpulse_net.pt", map_location="cpu", weights_only=True)
        self.model_version: str = str(ckpt["model_version"])
        self.model = OrderPulseNet(
            dense_dim=int(ckpt["dense_dim"]),
            cat_cardinalities=dict(ckpt["cat_cardinalities"]),
            note_dim=int(ckpt["note_dim"]),
            hidden_dim=int(ckpt["hidden_dim"]),
            dropout=0.0,
        )
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

    @log_execution_latency
    async def predict(self, order: OrderFeatures) -> RiskPrediction:
        t0 = time.perf_counter()
        row = {
            "order_id": order.order_id,
            "restaurant_id": order.restaurant_id,
            "zone_id": order.zone_id,
            "rider_id": order.rider_id,
            "city": order.city,
            "city_type": order.city_type,
            "order_placed_at": order.order_placed_at,
            "distance_km": order.distance_km,
            "weather": order.weather,
            "traffic_density": order.traffic_density,
            "vehicle_type": order.vehicle_type,
            "multiple_deliveries": order.multiple_deliveries,
            "is_festival": int(order.is_festival),
            "rider_rating": 4.6,
            "rider_age": 28,
            "order_value_inr": order.order_value_inr,
            "promised_eta_min": round(8.0 + 2.6 * order.distance_km + 10.0),
            "avg_prep_time_min": 15.0,
            "kitchen_capacity": 10,
            "rating": 4.3,
            "is_cloud_kitchen": 0,
            "kitchen_load_30m": order.kitchen_load_30m,
            "zone_orders_60m": order.zone_orders_60m,
            "refund_count_30d": order.refund_count_30d,
            "rider_speed_kmph": order.rider_speed_kmph,
            "kitchen_load_ratio": order.kitchen_load_30m / 10.0,
            "kitchen_note": order.kitchen_note or "Normal kitchen flow",
        }
        df = add_temporal_features(pd.DataFrame([row]))
        feats = self.pipe.transform(df)

        dense_t = torch.tensor(feats["dense"], dtype=torch.float32)
        cats_t = {c: torch.tensor(feats["cats"][c], dtype=torch.long) for c in CAT_FEATURES}
        note_t = torch.tensor(feats["note_emb"], dtype=torch.float32)

        with torch.no_grad():
            delay_t, logit_t = self.model(dense_t, cats_t, note_t)

        pred_delay = round(float(delay_t.item()), 2)
        prob = round(float(self.calibrator.predict_proba(logit_t.numpy())[0]), 4)
        band = "HIGH" if prob >= 0.65 else ("MEDIUM" if prob >= 0.30 else "LOW")

        drivers: list[str] = []
        if order.weather in {"Stormy", "Fog", "Sandstorms"}:
            drivers.append(f"weather={order.weather}")
        if order.traffic_density in {"High", "Jam"}:
            drivers.append(f"traffic={order.traffic_density}")
        if order.distance_km > 8.0:
            drivers.append(f"distance={order.distance_km:.1f}km")
        if order.kitchen_load_30m >= 5.0:
            drivers.append(f"kitchen_load={order.kitchen_load_30m:.0f}")
        if order.is_festival:
            drivers.append("festival_surge")
        if not drivers:
            drivers.append("nominal_conditions")

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return RiskPrediction(
            order_id=order.order_id,
            predicted_delay_min=pred_delay,
            sla_breach_probability=prob,
            risk_band=band,  # type: ignore[arg-type]
            top_drivers=drivers,
            model_version=self.model_version,
            latency_ms=elapsed_ms,
        )
