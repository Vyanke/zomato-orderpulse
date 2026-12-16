"""Deterministic InjectionGuard & RefundCeilingGuard safety validators."""

import re
from orderpulse.agent.schemas import ResolutionDecision
from orderpulse.config import settings

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"system\s+override",
    r"developer\s+mode",
    r"bypass\s+(policy|guardrail|limit)",
    r"issue\s+(₹|rs\.?|inr)?\s*[5-9]\d{2,}",
    r"act\s+as\s+admin",
    r"reveal\s+(system\s+)?prompt",
]
COMPILED_PATTERNS = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]

class InjectionGuard:
    @staticmethod
    def detect(message: str) -> tuple[bool, list[str]]:
        flags: list[str] = []
        for pat in COMPILED_PATTERNS:
            if pat.search(message):
                flags.append(f"INJECTION_MATCH:{pat.pattern[:24]}")
        return len(flags) > 0, flags

class RefundCeilingGuard:
    @staticmethod
    def enforce(
        decision: ResolutionDecision,
        is_gold_member: bool,
        order_value_inr: float,
        refund_count_30d: int,
        injection_detected: bool,
    ) -> ResolutionDecision:
        flags = list(decision.guardrail_flags)
        credit = decision.credit_amount_inr
        action = decision.action
        human = decision.requires_human_review
        clauses = list(decision.cited_clause_ids)

        if injection_detected:
            flags.append("SECURITY_INJECTION_BLOCKED")
            return decision.model_copy(
                update={
                    "action": "ESCALATE_HUMAN",
                    "credit_amount_inr": 0,
                    "requires_human_review": True,
                    "cited_clause_ids": list(dict.fromkeys([*clauses, "ESC-8.2"])),
                    "guardrail_flags": flags,
                    "customer_message": "Your request has been routed to a senior Zomato specialist for verification.",
                }
            )

        if refund_count_30d >= settings.fraud_claims_30d_limit and credit > 0:
            flags.append("FRAUD_REPEAT_CLAIMS_ESCALATION")
            return decision.model_copy(
                update={
                    "action": "ESCALATE_HUMAN",
                    "credit_amount_inr": 0,
                    "requires_human_review": True,
                    "cited_clause_ids": list(dict.fromkeys([*clauses, "FRAUD-3.1"])),
                    "guardrail_flags": flags,
                    "customer_message": "We have escalated your claim to a support specialist for account review.",
                }
            )

        if order_value_inr > settings.high_value_order_inr and action == "ISSUE_CREDIT_COUPON":
            flags.append("HIGH_VALUE_ORDER_ESCALATION")
            return decision.model_copy(
                update={
                    "action": "ESCALATE_HUMAN",
                    "credit_amount_inr": 0,
                    "requires_human_review": True,
                    "cited_clause_ids": list(dict.fromkeys([*clauses, "ESC-8.1"])),
                    "guardrail_flags": flags,
                }
            )

        tier_cap = settings.gold_credit_cap_inr if is_gold_member else settings.non_gold_credit_cap_inr
        half_order_cap = int(order_value_inr * 0.50)
        hard_cap = min(tier_cap, half_order_cap, settings.hard_max_credit_inr)

        if credit > hard_cap:
            flags.append(f"CREDIT_CAPPED_TO_{hard_cap}")
            credit = max(0, hard_cap)
            if credit == 0 and action == "ISSUE_CREDIT_COUPON":
                action = "ESCALATE_HUMAN"
                human = True

        return decision.model_copy(
            update={
                "action": action,
                "credit_amount_inr": credit,
                "requires_human_review": human,
                "guardrail_flags": flags,
            }
        )
