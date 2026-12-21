"""Step 2: find the chunks most relevant to a question.

Three modes, so they can be compared in the evaluation:
- bm25:   keyword search (good at exact terms like "TrOOP" or "ERR")
- dense:  embedding search with FAISS (good at meaning and paraphrases)
- hybrid: both, merged with Reciprocal Rank Fusion (RRF)

Build the embedding index once:  python -m rag.retriever
"""
import re
from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi

from rag import config
from rag.ingest import Chunk, load_chunks

STOPWORDS = set(
    "a an and are as at be by can do does for from how i if in is it its me my of on or so "
    "that the their them they this to was what when where which who why will with you your".split()
)


def tokenize(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


@dataclass
class Hit:
    chunk: Chunk
    score: float
    rank: int


class BM25Search:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(f"{c.title} {c.text}") for c in chunks])

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        order = np.argsort(scores)[::-1][:k]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]


class DenseSearch:
    """Embeds every chunk once, stores the vectors in a FAISS index, and searches by cosine similarity."""

    # BGE models work best when the query (not the passages) starts with this instruction.
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, chunks: list[Chunk], model_name: str = config.EMBEDDING_MODEL):
        import faiss
        from sentence_transformers import SentenceTransformer

        self.chunks = chunks
        self.query_prefix = self.QUERY_PREFIX if "bge" in model_name.lower() else ""
        self.model = SentenceTransformer(model_name)
        index_file = config.INDEX_DIR / f"{model_name.replace('/', '_')}_{len(chunks)}.faiss"
        if index_file.exists():
            self.index = faiss.read_index(str(index_file))
        else:
            vectors = self.model.encode(
                [f"{c.title}. {c.text}" for c in chunks],
                batch_size=32,
                normalize_embeddings=True,
                show_progress_bar=True,
            )
            self.index = faiss.IndexFlatIP(vectors.shape[1])  # inner product = cosine on normalised vectors
            self.index.add(np.asarray(vectors, dtype="float32"))
            index_file.parent.mkdir(parents=True, exist_ok=True)
            faiss.write_index(self.index, str(index_file))

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        vector = self.model.encode([self.query_prefix + query], normalize_embeddings=True)
        scores, ids = self.index.search(np.asarray(vector, dtype="float32"), k)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]


def reciprocal_rank_fusion(result_lists: list[list[tuple[int, float]]], k: int, rrf_k: int = 60) -> list[tuple[int, float]]:
    """Merge ranked lists: each chunk scores sum(1 / (rrf_k + rank)) over the lists it appears in."""
    fused: dict[int, float] = {}
    for results in result_lists:
        for rank, (idx, _) in enumerate(results, start=1):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (rrf_k + rank)
    return sorted(fused.items(), key=lambda x: x[1], reverse=True)[:k]


class Retriever:
    def __init__(self, chunks: list[Chunk] | None = None, mode: str = config.RETRIEVAL_MODE):
        if mode not in {"bm25", "dense", "hybrid"}:
            raise ValueError(f"unknown retrieval mode: {mode}")
        self.chunks = chunks if chunks is not None else load_chunks()
        self.mode = mode
        self.bm25 = BM25Search(self.chunks) if mode in {"bm25", "hybrid"} else None
        self.dense = DenseSearch(self.chunks) if mode in {"dense", "hybrid"} else None

    def search(self, query: str, k: int = config.TOP_K) -> list[Hit]:
        if self.mode == "bm25":
            results = self.bm25.search(query, k)
        elif self.mode == "dense":
            results = self.dense.search(query, k)
        else:
            pool = max(k * 4, 20)  # look deeper in each list before fusing
            results = reciprocal_rank_fusion([self.bm25.search(query, pool), self.dense.search(query, pool)], k)
        return [Hit(chunk=self.chunks[i], score=s, rank=r) for r, (i, s) in enumerate(results, start=1)]


if __name__ == "__main__":
    retriever = Retriever(mode="hybrid")
    for hit in retriever.search("What drugs are excluded from Part D?", k=3):
        print(hit.rank, round(hit.score, 4), hit.chunk.chunk_id, hit.chunk.text[:100])
