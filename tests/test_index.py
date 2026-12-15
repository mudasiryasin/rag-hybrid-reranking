import builtins

import numpy as np
import pytest

from rag_hybrid.config import ROOT, load_config
from rag_hybrid.embedding import normalise
from rag_hybrid.index import IndexMismatch, VectorIndex, load_index, make_meta
from rag_hybrid.pipeline import load_chunks

EMB = {"model": "m", "revision": "r"}


@pytest.fixture
def vectors():
    return normalise(np.random.default_rng(0).normal(size=(300, 32)))


def test_build_save_and_load(vectors, tmp_path):
    built = VectorIndex(vectors, make_meta(vectors, "abc", EMB))
    built.save(tmp_path)
    loaded = load_index(tmp_path, "abc", EMB)
    assert loaded.backend == "faiss" and loaded.meta["count"] == 300
    assert loaded.search(vectors[7], 5) == built.search(vectors[7], 5)
    assert loaded.search(vectors[7], 1)[0][0] == 7


def test_faiss_equals_numpy_top_5(vectors):
    f, n = VectorIndex(vectors, backend="faiss"), VectorIndex(vectors, backend="numpy")
    for q in normalise(np.random.default_rng(1).normal(size=(50, 32))):
        a, b = f.search(q, 5), n.search(q, 5)
        assert [i for i, _ in a] == [i for i, _ in b]
        assert np.allclose([s for _, s in a], [s for _, s in b], atol=1e-5)


def test_falls_back_to_numpy_without_faiss(vectors, monkeypatch):
    real = builtins.__import__

    def no_faiss(name, *args, **kw):
        if name == "faiss":
            raise ImportError(name)
        return real(name, *args, **kw)

    monkeypatch.setattr(builtins, "__import__", no_faiss)
    assert VectorIndex(vectors).backend == "numpy"
    with pytest.raises(ImportError):
        VectorIndex(vectors, backend="faiss")


@pytest.mark.parametrize("digest, emb, problem", [
    ("other", EMB, "corpus checksum"), ("abc", {"model": "m", "revision": "new"}, "embedding model")])
def test_stale_index_is_refused(vectors, tmp_path, digest, emb, problem):
    VectorIndex(vectors, make_meta(vectors, "abc", EMB)).save(tmp_path)
    with pytest.raises(IndexMismatch, match=problem):
        load_index(tmp_path, digest, emb)


def test_damaged_vectors_are_refused(vectors, tmp_path):
    VectorIndex(vectors, make_meta(vectors, "abc", EMB)).save(tmp_path)
    np.save(tmp_path / "embeddings.npy", vectors[::-1])
    with pytest.raises(IndexMismatch, match="vector checksum"):
        load_index(tmp_path, "abc", EMB)


def test_missing_index_says_what_to_run(tmp_path):
    with pytest.raises(IndexMismatch, match="build-index"):
        load_index(tmp_path, "abc", EMB)


def test_shipped_index_matches_corpus_and_backends_agree():
    cfg = load_config()
    chunks, digest = load_chunks(cfg)
    f = load_index(ROOT / "index", digest, cfg["embedding"], "faiss")
    n = load_index(ROOT / "index", digest, cfg["embedding"], "numpy")
    assert len(f.vectors) == len(chunks) and f.vectors.shape[1] == cfg["embedding"]["dim"]
    assert np.allclose(np.linalg.norm(f.vectors, axis=1), 1, atol=1e-5)
    for v in f.vectors[::40]:
        noisy = normalise([v + np.random.default_rng(2).normal(scale=0.02, size=v.shape)])[0]
        assert [i for i, _ in f.search(noisy, 5)] == [i for i, _ in n.search(noisy, 5)]
