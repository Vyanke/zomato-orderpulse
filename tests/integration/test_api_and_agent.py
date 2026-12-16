from fastapi.testclient import TestClient
from orderpulse.api.main import app

def test_api_endpoints_end_to_end():
    with TestClient(app) as client:
        h = client.get("/v1/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        r = client.post(
            "/v1/risk/score",
            json={
                "order_id": "ZMT-BLR-20240815-100010",
                "order_placed_at": "2024-08-15T20:15:00",
                "distance_km": 7.5,
                "weather": "Stormy",
                "traffic_density": "Jam",
                "is_festival": True,
                "order_value_inr": 650.0,
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert 0.0 <= body["sla_breach_probability"] <= 1.0

        res = client.post(
            "/v1/agent/resolve",
            json={
                "order_id": "ZMT-BLR-20240815-100010",
                "is_gold_member": False,
                "order_value_inr": 600.0,
                "promised_eta_min": 30,
                "actual_delivery_min": 58,
                "customer_message": "Order is 28 mins late, please issue credit",
            },
        )
        assert res.status_code == 200
        dec = res.json()
        assert dec["action"] == "ISSUE_CREDIT_COUPON"
        assert dec["credit_amount_inr"] <= 150
