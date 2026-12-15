"""The RAG B pipeline: BM25 and dense search in parallel, rank fusion, cross-encoder reranking."""
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from .bm25 import BM25Index
from .chunking import Chunker, read_jsonl, sha256, to_jsonl
from .config import ROOT
from .embedding import Embedder, token_counter
from .fusion import rrf
from .index import VectorIndex, load_index, make_meta
from .llm import Generation, Provider
from .prompt import build_messages, cited_numbers, is_insufficient
from .rerank import Reranker, rerank

Ranked = list[tuple[int, float]]  # (chunk position, score), best first


@dataclass
class Hit:
    rank: int
    score: float
    chunk: dict


@dataclass
class Stages:
    """The ranked list after every retrieval stage, and how long each took in milliseconds."""
    bm25: Ranked
    dense: Ranked
    fused: Ranked
    reranked: Ranked
    ms: dict = field(default_factory=dict)


@dataclass
class Result:
    question: str
    hits: list[Hit]
    messages: list[dict]
    stages: Stages
    generation: Generation | None = None

    @property
    def insufficient(self) -> bool:
        return bool(self.generation) and is_insufficient(self.generation.text)

    @property
    def citations(self) -> list[int]:
        return cited_numbers(self.generation.text) if self.generation else []

    @property
    def cited(self) -> list[Hit]:
        return [self.hits[n - 1] for n in self.citations if 1 <= n <= len(self.hits)]

    @property
    def bad_citations(self) -> list[int]:
        return [n for n in self.citations if not 1 <= n <= len(self.hits)]


def load_chunks(cfg: dict) -> tuple[list[dict], str]:
    """Read the shipped chunks and check that they are the expected ones."""
    path, expected = ROOT / cfg["corpus"]["chunks"], cfg["corpus"]["chunks_sha256"]
    digest = sha256(path.read_bytes())
    if digest != expected:
        raise RuntimeError(f"{path.name} has checksum {digest[:12]}..., expected {expected[:12]}...")
    return read_jsonl(path), digest


def rebuild_chunks(cfg: dict) -> list[dict]:
    """Chunk the cleaned blocks again, from scratch."""
    chunker = Chunker(cfg["chunking"], token_counter(cfg["embedding"]), cfg["corpus"]["base_url"])
    return chunker.chunk(read_jsonl(ROOT / cfg["corpus"]["blocks"]))


def build_index(cfg: dict, log=print) -> VectorIndex:
    """Build the dense index. The BM25 index needs no file: it is rebuilt from the chunks on loading."""
    start = time.perf_counter()
    chunks = rebuild_chunks(cfg)
    data = to_jsonl(chunks)
    digest = sha256(data)
    if digest != cfg["corpus"]["chunks_sha256"]:
        raise RuntimeError("Chunking gave a different result from chunks_sha256 in config.toml. "
                           f"If you changed the corpus or chunk settings on purpose, set that value to {digest}.")
    (ROOT / cfg["corpus"]["chunks"]).write_bytes(data)
    log(f"Chunked: {len(chunks)} chunks, checksum matches ({time.perf_counter() - start:.1f} s)")
    embedder, texts, parts = Embedder(cfg["embedding"]), [c["text"] for c in chunks], []
    for i in range(0, len(texts), 96):
        parts.append(embedder.passages(texts[i:i + 96]))
        log(f"Embedded {min(i + 96, len(texts))}/{len(texts)} ({time.perf_counter() - start:.0f} s)")
    vectors = np.vstack(parts)
    index = VectorIndex(vectors, make_meta(vectors, digest, cfg["embedding"]), cfg["index"]["backend"])
    index.save(ROOT / cfg["index"]["dir"])
    log(f"Saved {index.backend} index: {len(vectors)} vectors of {vectors.shape[1]} dimensions")
    return index


def timed(fn, *args):
    start = time.perf_counter()
    value = fn(*args)
    return value, (time.perf_counter() - start) * 1000


class HybridRAG:
    def __init__(self, cfg: dict, chunks: list[dict], index: VectorIndex, bm25: BM25Index, embedder, reranker,
                 provider: Provider | None = None):
        self.cfg, self.chunks, self.index, self.bm25 = cfg, chunks, index, bm25
        self.embedder, self.reranker, self.provider = embedder, reranker, provider

    @classmethod
    def load(cls, cfg: dict, provider: Provider | None = None, backend: str | None = None) -> "HybridRAG":
        chunks, digest = load_chunks(cfg)
        index = load_index(ROOT / cfg["index"]["dir"], digest, cfg["embedding"], backend or cfg["index"]["backend"])
        bm25 = BM25Index([c["text"] for c in chunks])
        return cls(cfg, chunks, index, bm25, Embedder(cfg["embedding"]), Reranker(cfg["reranker"]), provider)

    def search_stages(self, question: str) -> Stages:
        r, start = self.cfg["retrieval"], time.perf_counter()
        with ThreadPoolExecutor(max_workers=2) as pool:
            keyword = pool.submit(timed, self.bm25.search, question, r["bm25_k"])
            dense = pool.submit(timed, lambda: self.index.search(self.embedder.query(question), r["dense_k"]))
            (bm25_hits, bm25_ms), (dense_hits, dense_ms) = keyword.result(), dense.result()
        fused, fuse_ms = timed(rrf, [[i for i, _ in bm25_hits], [i for i, _ in dense_hits]], r["rrf_k"], r["fused_k"])
        candidates = [i for i, _ in fused]
        texts = [self.chunks[i]["text"] for i in candidates]
        reranked, rerank_ms = timed(rerank, self.reranker, question, candidates, texts)
        ms = {"bm25": bm25_ms, "dense": dense_ms, "fuse": fuse_ms, "rerank": rerank_ms,
              "total": (time.perf_counter() - start) * 1000}
        return Stages(bm25_hits, dense_hits, fused, reranked, ms)

    def retrieve(self, question: str) -> Result:
        stages = self.search_stages(question)
        best = stages.reranked[:self.cfg["retrieval"]["top_k"]]
        hits = [Hit(rank, score, self.chunks[i]) for rank, (i, score) in enumerate(best, 1)]
        return Result(question, hits, build_messages(question, [h.chunk for h in hits]), stages)

    def ask(self, question: str) -> Result:
        result = self.retrieve(question)
        if self.provider:
            result.generation = self.provider.generate(result.messages)
        return result
