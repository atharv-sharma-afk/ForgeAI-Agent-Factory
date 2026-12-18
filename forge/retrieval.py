"""Embeddings + cosine-similarity retrieval with NumPy (no vector DB)."""
from __future__ import annotations
import hashlib, re
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from .documents import Document, chunk_text

CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache"
_ST_MODEL = None


class HashingEmbedder:
    """Dependency-free fallback (word + bigram hashing). Used for unit tests / offline use.
    Real runs use SentenceTransformerEmbedder."""
    name = "hashing-512"
    dim = 512
    default_threshold = 0.10   # similarity scale differs per embedder
    ground_low, ground_high = 0.08, 0.15
    oos_max = 0.35
    STOP = set("the a an of to and or in on for is are was be by with as at it this that from".split())

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            words = [w for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in self.STOP]
            feats = words + [a + "_" + b for a, b in zip(words, words[1:])]
            for f in feats:
                h = int(hashlib.md5(f.encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0 if "_" not in f else 0.5
        return _normalize(out)


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.name = model_name
        self.default_threshold = 0.30
        self.ground_low, self.ground_high = 0.20, 0.35
        self.oos_max = 0.45
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> np.ndarray:
        return _normalize(np.asarray(self.model.encode(texts, show_progress_bar=False), dtype=np.float32))


def _normalize(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1
    return m / n


_EMB_SINGLETON = None


def get_embedder(prefer_real: bool = True):
    global _EMB_SINGLETON
    if _EMB_SINGLETON is None:
        if prefer_real:
            try:
                _EMB_SINGLETON = SentenceTransformerEmbedder()
            except Exception:
                print("[forge] sentence-transformers unavailable -> using hashing fallback embedder")
                _EMB_SINGLETON = HashingEmbedder()
        else:
            _EMB_SINGLETON = HashingEmbedder()
    return _EMB_SINGLETON


@dataclass
class Chunk:
    source: str
    text: str
    idx: int


@dataclass
class Hit:
    source: str
    text: str
    score: float


class Index:
    def __init__(self, docs: list[Document], chunk_size: int, overlap: int, embedder=None):
        self.embedder = embedder or get_embedder()
        self.chunks: list[Chunk] = []
        for d in docs:
            for i, c in enumerate(chunk_text(d.text, chunk_size, overlap)):
                self.chunks.append(Chunk(d.name, c, i))
        if not self.chunks:
            raise ValueError("No text chunks could be built from the documents.")
        self.matrix = self._embed([c.text for c in self.chunks])

    def _embed(self, texts: list[str]) -> np.ndarray:
        key = hashlib.sha1((self.embedder.name + "||".join(texts)).encode()).hexdigest()
        f = CACHE_DIR / f"emb_{key}.npy"
        if f.exists():
            return np.load(f)
        CACHE_DIR.mkdir(exist_ok=True)
        m = self.embedder.encode(texts)
        np.save(f, m)
        return m

    def search(self, query: str, top_k: int = 4, threshold: float = 0.3) -> list[Hit]:
        q = self.embedder.encode([query])[0]
        sims = self.matrix @ q
        order = np.argsort(-sims)[:top_k]
        return [Hit(self.chunks[i].source, self.chunks[i].text, float(sims[i]))
                for i in order if sims[i] >= threshold]
