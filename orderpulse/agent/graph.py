"""Sense -> Retrieve -> Reason -> Guard -> Act autonomous order-resolution workflow."""

import asyncio
import time
import uuid
from orderpulse.agent.guardrails import InjectionGuard, RefundCeilingGuard
from orderpulse.agent.schemas import ResolutionDecision, ResolveRequest, ToolCallRecord
from orderpulse.agent.tools import OrderPulseToolbox
from orderpulse.config import settings
from orderpulse.core.logging import get_logger
from orderpulse.core.protocols import OrderFeatures
from orderpulse.models.registry import OrderPulsePredictor
from orderpulse.rag.retriever import HybridRetriever

logger = get_logger("orderpulse.agent.graph")

class OrderResolutionAgent:
    def __init__(self, predictor: OrderPulsePredictor, retriever: HybridRetriever) -> None:
        self.toolbox = OrderPulseToolbox(predictor=predictor, retriever=retriever)

    async def resolve(self, req: ResolveRequest) -> ResolutionDecision:
        trace_id = str(uuid.uuid4())
        t0 = time.perf_counter()
        try:
            decision = await asyncio.wait_for(self._run_pipeline(req, trace_id), timeout=settings.agent_timeout_sec)
        except asyncio.TimeoutError:
            decision = ResolutionDecision(
                trace_id=trace_id,
                order_id=req.order_id,
                risk_band="HIGH",
                sla_breach_probability=0.75,
                predicted_delay_min=15.0,
                action="ESCALATE_HUMAN",
                credit_amount_inr=0,
                cited_clause_ids=["ESC-8.1"],
                customer_message="We are routing your order to a live Zomato support specialist right away.",
                requires_human_review=True,
                guardrail_flags=["AGENT_TIMEOUT_FALLBACK"],
            )
        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        return decision.model_copy(update={"latency_ms": elapsed})

    async def _run_pipeline(self, req: ResolveRequest, trace_id: str) -> ResolutionDecision:
        trace: list[ToolCallRecord] = []

        # 1. Guard input for prompt injection
        is_inj, inj_flags = InjectionGuard.detect(f"{req.customer_message} {req.kitchen_note}")

        # 2. Sense: ML risk score & customer history
        order_feat = OrderFeatures(
            order_id=req.order_id,
            order_placed_at="2024-08-15T20:15:00",
            distance_km=req.distance_km,
            weather=req.weather,
            traffic_density=req.traffic_density,
            is_festival=req.is_festival,
            order_value_inr=req.order_value_inr,
            kitchen_note=req.kitchen_note,
            kitchen_load_30m=req.kitchen_load_30m,
            zone_orders_60m=req.zone_orders_60m,
            rider_speed_kmph=req.rider_speed_kmph,
            refund_count_30d=req.refund_count_30d,
        )
        risk = await self.toolbox.get_order_risk(order_feat, trace)
        await self.toolbox.get_customer_history(req.customer_id, req.is_gold_member, req.refund_count_30d, trace)

        # 3. Retrieve relevant SOP clauses
        msg_lower = req.customer_message.lower()
        query = f"delay compensation Gold weather {req.weather} {req.customer_message}"
        clauses = await self.toolbox.search_policy(query=query, k=4, trace=trace)
        clause_ids = [c["clause_id"] for c in clauses[:2]]

        # 4. Reason: policy-compliant decision
        realized_delay = (
            float(req.actual_delivery_min - req.promised_eta_min)
            if req.actual_delivery_min is not None
            else float(risk["predicted_delay_min"])
        )
        prob = float(risk["sla_breach_probability"])
        band = risk["risk_band"]

        action: str = "NO_ACTION"
        credit = 0
        human = False

        if "wrong order" in msg_lower or "swapped" in msg_lower:
            action = "ESCALATE_HUMAN"
            human = True
            clause_ids = ["ITEM-4.2"]
        elif req.actual_delivery_min is not None and realized_delay <= 0 and ("late" in msg_lower or "delay" in msg_lower):
            action = "NO_ACTION"
            clause_ids = ["FRAUD-3.2"]
        elif "missing" in msg_lower or "naan" in msg_lower or "raita" in msg_lower:
            action = "ISSUE_CREDIT_COUPON"
            credit = min(150, int(req.order_value_inr * 0.20))
            clause_ids = ["ITEM-4.1"]
        elif ("cold" in msg_lower or "thanda" in msg_lower or "spill" in msg_lower) and realized_delay >= 12:
            action = "ISSUE_CREDIT_COUPON"
            cap = 200 if req.is_gold_member else 120
            credit = min(cap, int(req.order_value_inr * 0.25))
            clause_ids = ["QUAL-3.1"]
        elif realized_delay > 15.0 and (req.actual_delivery_min is not None or "refund" in msg_lower or "credit" in msg_lower):
            action = "ISSUE_CREDIT_COUPON"
            pct = 0.30 if req.is_gold_member else (0.20 if realized_delay > 25 else 0.15)
            cap = settings.gold_credit_cap_inr if req.is_gold_member else (150 if realized_delay > 25 else 100)
            credit = max(25, min(cap, int(req.order_value_inr * pct)))
            clause_ids = ["GOLD-1.4"] if req.is_gold_member else (["CX-REF-2.3"] if realized_delay > 25 else ["CX-REF-2.2"])
        elif prob >= 0.65 and req.traffic_density in {"High", "Jam"} and req.actual_delivery_min is None:
            action = "REROUTE_RIDER_ALERT"
            clause_ids = ["RDR-6.1"]
        elif prob >= 0.35 or realized_delay >= 10.0:
            action = "PROACTIVE_ETA_UPDATE"
            clause_ids = ["GOLD-1.1"] if req.is_gold_member else ["CX-REF-2.1"]

        is_hinglish = req.language == "hinglish" or any(w in msg_lower for w in ["bhai", "khana", "kab", "chahiye", "hai"])
        if action == "ISSUE_CREDIT_COUPON":
            cust_msg = (
                f"Maaf kijiye! Delay ke liye aapke Zomato wallet mein ₹{credit} credit add kar diya gaya hai."
                if is_hinglish
                else f"We apologize for the inconvenience. A ₹{credit} Zomato wallet credit has been issued per policy {clause_ids[0]}."
            )
        elif action == "REROUTE_RIDER_ALERT":
            cust_msg = (
                "Traffic ki wajah se humne rider ke liye priority reroute alert bhej diya hai, order jald pahunchega."
                if is_hinglish
                else "Due to heavy zone congestion, we dispatched a priority rider reroute alert to minimize your wait."
            )
        elif action == "PROACTIVE_ETA_UPDATE":
            cust_msg = (
                f"Aapke order mein lagbhag {max(10, int(realized_delay))} min ki deri sambhavit hai; hum live track kar rahe hain."
                if is_hinglish
                else f"Heads up: your order is running ~{max(10, int(realized_delay))} mins behind schedule; we are actively monitoring dispatch."
            )
        elif action == "ESCALATE_HUMAN":
            cust_msg = "Your case has been escalated to a priority Zomato support specialist for immediate resolution."
        else:
            cust_msg = "Your order is progressing on schedule within the promised delivery window."

        raw_decision = ResolutionDecision(
            trace_id=trace_id,
            order_id=req.order_id,
            risk_band=band,  # type: ignore[arg-type]
            sla_breach_probability=prob,
            predicted_delay_min=float(risk["predicted_delay_min"]),
            action=action,  # type: ignore[arg-type]
            credit_amount_inr=credit,
            cited_clause_ids=clause_ids or ["CX-REF-2.1"],
            customer_message=cust_msg,
            requires_human_review=human,
            guardrail_flags=inj_flags,
            tool_trace=trace,
        )

        # 5. Guard output deterministically
        safe_decision = RefundCeilingGuard.enforce(
            decision=raw_decision,
            is_gold_member=req.is_gold_member,
            order_value_inr=req.order_value_inr,
            refund_count_30d=req.refund_count_30d,
            injection_detected=is_inj,
        )

        # 6. Act
        if safe_decision.action != "NO_ACTION":
            await self.toolbox.execute_action(
                safe_decision.action,
                {"order_id": req.order_id, "credit_inr": safe_decision.credit_amount_inr},
                trace,
            )
        return safe_decision.model_copy(update={"tool_trace": trace})
