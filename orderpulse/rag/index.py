"""Builds and persists the FAISS IndexFlatIP + BM25 hybrid policy index."""

import pickle
import faiss
from orderpulse.config import settings
from orderpulse.core.logging import get_logger
from orderpulse.rag.chunker import parse_policy_directory
from orderpulse.rag.embedder import PolicyEmbedder

logger = get_logger("orderpulse.rag.index")

def build_policy_index() -> int:
    settings.index_dir.mkdir(parents=True, exist_ok=True)
    chunks = parse_policy_directory(settings.policies_dir)
    corpus_texts = [f"{c.clause_id} {c.section} {c.text}" for c in chunks]

    embedder = PolicyEmbedder(dim=32, seed=settings.seed)
    dense_vecs = embedder.fit_transform(corpus_texts)

    index = faiss.IndexFlatIP(dense_vecs.shape[1])
    index.add(dense_vecs)
    faiss.write_index(index, str(settings.index_dir / "policy.faiss"))

    with open(settings.index_dir / "policy_store.pkl", "wb") as f:
        pickle.dump({"chunks": chunks, "embedder": embedder, "corpus_texts": corpus_texts}, f)

    logger.info(f"Built FAISS + BM25 policy index over {len(chunks)} SOP clauses.")
    return len(chunks)

if __name__ == "__main__":
    build_policy_index()
