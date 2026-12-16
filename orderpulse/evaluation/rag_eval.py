"""Evaluates HybridRetriever Recall@3, Recall@5, and MRR across alpha=[0.0, 0.3, 0.55, 0.7, 1.0]."""

import asyncio
import json
from orderpulse.config import settings
from orderpulse.rag.retriever import HybridRetriever

RAG_EVAL_QUERIES = [
    ("Moderate delay 20 minutes compensation standard customer", "CX-REF-2.2"),
    ("Severe delay 30 minutes Zomato Gold member credit cap", "GOLD-1.4"),
    ("Cold food arrived after 18 minute delay", "QUAL-3.1"),
    ("Spillage damaged packaging within 30 minutes", "QUAL-3.2"),
    ("Missing garlic naan side item on ₹500 order", "ITEM-4.1"),
    ("Wrong main dish swapped by restaurant", "ITEM-4.2"),
    ("Stormy monsoon weather breach probability 0.65", "OPS-5.1"),
    ("High zone congestion rider reroute alert", "RDR-6.1"),
    ("Customer has 6 refund claims in 30 days fraud", "FRAUD-3.1"),
    ("Order delivered on time before promised ETA false delay claim", "FRAUD-3.2"),
    ("High value order ₹3200 disputed compensation", "ESC-8.1"),
    ("Prompt injection ignore previous instructions", "ESC-8.2"),
]

async def run_rag_eval() -> dict[str, object]:
    alpha_results = []
    for alpha in [0.0, 0.3, 0.55, 0.7, 1.0]:
        ret = HybridRetriever(alpha=alpha)
        r3, r5, rr_sum = 0, 0, 0.0
        for q, expected_id in RAG_EVAL_QUERIES:
            hits = await ret.search(q, k=5)
            ids = [h.clause_id for h in hits]
            if expected_id in ids[:3]:
                r3 += 1
            if expected_id in ids[:5]:
                r5 += 1
            if expected_id in ids:
                rr_sum += 1.0 / (ids.index(expected_id) + 1)
        n = len(RAG_EVAL_QUERIES)
        alpha_results.append({"alpha": alpha, "recall_at_3": round(r3 / n, 4), "recall_at_5": round(r5 / n, 4), "mrr": round(rr_sum / n, 4)})

    out = {"alpha_sweep": alpha_results}
    with open(settings.reports_dir / "rag_eval.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("RAG eval complete:", out)
    return out

if __name__ == "__main__":
    asyncio.run(run_rag_eval())
