"""L2-normalized embedding encoder (SentenceTransformer with deterministic TF-IDF/SVD offline fallback)."""

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

class PolicyEmbedder:
    def __init__(self, dim: int = 64, seed: int = 42) -> None:
        self.dim = dim
        self.seed = seed
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=512)
        self.svd = TruncatedSVD(n_components=dim, random_state=seed)
        self.fitted = False

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        tfidf = self.vectorizer.fit_transform(texts)
        n_comp = min(self.dim, max(1, tfidf.shape[1] - 1))
        if n_comp != self.dim:
            self.svd = TruncatedSVD(n_components=n_comp, random_state=self.seed)
        vecs = self.svd.fit_transform(tfidf).astype(np.float32)
        self.fitted = True
        return self._l2_normalize(vecs)

    def encode(self, texts: list[str]) -> np.ndarray:
        assert self.fitted, "PolicyEmbedder must be fitted before encode"
        vecs = self.svd.transform(self.vectorizer.transform(texts)).astype(np.float32)
        return self._l2_normalize(vecs)

    @staticmethod
    def _l2_normalize(vecs: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / np.maximum(norms, 1e-8)
