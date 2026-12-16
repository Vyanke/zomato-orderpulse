"""HybridRetriever combining FAISS dense cosine similarity and BM25 lexical scoring with alpha tuning."""

import pickle
import re
from typing import Any
import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from orderpulse.config import settings
from orderpulse.core.protocols import PolicyChunk

TOKEN_RE = re.compile(r"[a-z0-9_.-]+")

def _tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())

class HybridRetriever:
    def __init__(self, alpha: float = 0.55) -> None:
        self.alpha = alpha
        self.index = faiss.read_index(str(settings.index_dir / "policy.faiss"))
        with open(settings.index_dir / "policy_store.pkl", "rb") as f:
            store = pickle.load(f)
        self.chunks: list[PolicyChunk] = store["chunks"]
        self.embedder = store["embedder"]
        tokenized = [_tokenize(t) for t in store["corpus_texts"]]
        self.bm25 = BM25Okapi(tokenized)

    async def search(
        self,
        query: str,
        k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[PolicyChunk]:
        q_vec = self.embedder.encode([query])
        dense_scores_raw, dense_ids = self.index.search(q_vec, len(self.chunks))
        dense_map = {int(idx): float(sc) for idx, sc in zip(dense_ids[0], dense_scores_raw[0]) if idx >= 0}

        d_arr = np.array([dense_map.get(i, 0.0) for i in range(len(self.chunks))], dtype=np.float32)
        if d_arr.max() > d_arr.min():
            d_norm = (d_arr - d_arr.min()) / (d_arr.max() - d_arr.min())
        else:
            d_norm = np.zeros_like(d_arr)

        b_arr = np.array(self.bm25.get_scores(_tokenize(query)), dtype=np.float32)
        if b_arr.max() > b_arr.min():
            b_norm = (b_arr - b_arr.min()) / (b_arr.max() - b_arr.min())
        else:
            b_norm = np.zeros_like(b_arr)

        hybrid = self.alpha * d_norm + (1.0 - self.alpha) * b_norm

        # Exact clause ID boost if referenced in query
        q_upper = query.upper()
        for idx, ch in enumerate(self.chunks):
            if ch.clause_id in q_upper:
                hybrid[idx] += 0.50

        ranked = np.argsort(hybrid)[::-1]
        results: list[PolicyChunk] = []
        for idx in ranked:
            ch = self.chunks[int(idx)]
            if filters and "max_credit_min" in filters and ch.max_credit_inr < int(filters["max_credit_min"]):
                continue
            results.append(
                PolicyChunk(
                    clause_id=ch.clause_id,
                    section=ch.section,
                    text=ch.text,
                    max_credit_inr=ch.max_credit_inr,
                    score=round(float(hybrid[int(idx)]), 4),
                )
            )
            if len(results) >= k:
                break
        return results
