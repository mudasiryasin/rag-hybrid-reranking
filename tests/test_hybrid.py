"""Tests for what RAG B adds: keyword search, rank fusion, reranking, and the pipeline that joins them."""
import pytest

from rag_hybrid import rerank as rerank_module
from rag_hybrid.bm25 import BM25Index, tokenize
from rag_hybrid.cli import show_answer, trace_text
from rag_hybrid.config import load_config
from rag_hybrid.embedding import normalise
from rag_hybrid.fusion import rrf
from rag_hybrid.index import VectorIndex, make_meta
from rag_hybrid.llm import Generation
from rag_hybrid.pipeline import HybridRAG, load_chunks
from rag_hybrid.prompt import INSUFFICIENT
from rag_hybrid.rerank import Reranker, rerank

# --- tokenizer ---


def test_underscored_names_stay_whole():
    assert tokenize("lru_cache and __init__") == ["lru_cache", "and", "__init__"]


def test_dotted_names_stay_whole_and_also_match_in_part():
    assert tokenize("Path.mkdir()") == ["path.mkdir", "mkdir", "path"]
    doc = tokenize("pathlib.Path.mkdir")
    for name in ("pathlib.path.mkdir", "path.mkdir", "mkdir", "pathlib", "path"):
        assert name in doc


def test_sentence_punctuation_is_not_part_of_a_name():
    assert tokenize("Call json.dumps. Then stop.") == ["call", "json.dumps", "dumps", "json", "then", "stop"]


def test_numbers_and_keywords_are_kept_but_question_words_are_not():
    assert tokenize("What is 0.1 in Python 3.13?") == ["is", "0.1", "in", "python", "3.13"]
    assert tokenize("maxsize=None") == ["maxsize", "none"]


# --- BM25 ---

def test_bm25_finds_the_exact_identifier():
    docs = ["functools.lru_cache saves results", "a cache saves results too", "functools.reduce folds a list", "other words"]
    hits = BM25Index(docs).search("What does lru_cache do?", 4)
    assert [i for i, _ in hits] == [0]  # chunks without a matching term are left out


def test_bm25_scores_are_sorted_and_limited():
    docs = [f"sort {'key ' * n} item{n}" for n in range(1, 8)] + ["nothing"] * 20
    hits = BM25Index(docs).search("sort key", 3)
    assert len(hits) == 3
    assert [s for _, s in hits] == sorted((s for _, s in hits), reverse=True)


def test_bm25_without_any_match_returns_nothing():
    assert BM25Index(["alpha beta", "gamma delta"]).search("zzz", 5) == []


def test_bm25_on_the_real_corpus_finds_lru_cache():
    chunks, _ = load_chunks(load_config())
    best, _ = BM25Index([c["text"] for c in chunks]).search("lru_cache", 1)[0]
    assert "functools.lru_cache" in chunks[best]["sections"] or "lru_cache" in chunks[best]["text"]


# --- Reciprocal Rank Fusion ---

def test_rrf_matches_a_hand_calculation():
    # List 1: A, B, C. List 2: C, A, D. k = 60.
    # A = 1/61 + 1/62 = 0.0163934 + 0.0161290 = 0.0325225
    # C = 1/63 + 1/61 = 0.0158730 + 0.0163934 = 0.0322664
    # B = 1/62 = 0.0161290        D = 1/63 = 0.0158730
    a, b, c, d = 10, 11, 12, 13
    fused = rrf([[a, b, c], [c, a, d]], k=60, top=10)
    assert [i for i, _ in fused] == [a, c, b, d]
    assert [s for _, s in fused] == pytest.approx([0.0325225, 0.0322664, 0.0161290, 0.0158730], abs=1e-7)


def test_rrf_ties_and_limit():
    assert [i for i, _ in rrf([[5, 6], [7, 8]], k=60, top=3)] == [5, 7, 6]


def test_rrf_with_one_empty_list():
    assert [i for i, _ in rrf([[], [3, 1]], k=60, top=5)] == [3, 1]


# --- reranking ---

class FakeReranker:
    """Scores a text by how often it contains the word 'best'."""

    def scores(self, question, texts):
        return [float(t.count("best")) for t in texts]


def test_reranker_orders_by_score_and_keeps_fused_order_on_ties():
    ranked = rerank(FakeReranker(), "q", [4, 7, 2, 9], ["x", "best best", "y", "best"])
    assert ranked == [(7, 2.0), (9, 1.0), (4, 0.0), (2, 0.0)]


def test_reranking_nothing_gives_nothing():
    assert rerank(FakeReranker(), "q", [], []) == []


@pytest.mark.model
def test_real_reranker_prefers_the_relevant_text():
    cfg = load_config()["reranker"]
    if not rerank_module.is_downloaded(cfg):
        pytest.skip("reranker model not downloaded")
    texts = ["The stock market fell.", "Use json.loads to parse a JSON string.", "Cats sleep all day."]
    assert rerank(Reranker(cfg), "How do I parse JSON?", [0, 1, 2], texts)[0][0] == 1


# --- the whole pipeline, with fake models ---

VOCAB = ["cache", "path", "sort", "json"]
TEXTS = {"functools": "lru_cache cache results", "pathlib": "path joins path", "sorting": "sort by key best", "json": "json text"}


class FakeEmbedder:
    def query(self, text):
        return self.passages([text])[0]

    def passages(self, texts):
        return normalise([[t.lower().count(w) + 0.01 for w in VOCAB] for t in texts])


class FakeProvider:
    def __init__(self, text):
        self.text, self.seen = text, None

    def generate(self, messages):
        self.seen = messages
        usage = {"prompt_tokens": 1, "completion_tokens": 1, "finish_reason": "stop"}
        return Generation(self.text, "fake-model", 0.1, 1, usage)


def make_rag(answer=None):
    cfg = load_config()
    cfg["retrieval"]["top_k"] = 2
    chunks = [{"id": f"library/{p}#000", "page": f"library/{p}", "page_title": p, "section_path": [p], "sections": [p],
               "url": f"https://example.org/{p}.html#{p}", "tokens": 5, "text": t} for p, t in TEXTS.items()]
    vectors = FakeEmbedder().passages(list(TEXTS.values()))
    index = VectorIndex(vectors, make_meta(vectors, "abc", {"model": "m", "revision": "r"}))
    return HybridRAG(cfg, chunks, index, BM25Index(list(TEXTS.values())), FakeEmbedder(), FakeReranker(),
                     FakeProvider(answer) if answer else None)


def test_every_stage_runs_and_the_reranker_decides_the_final_order():
    r = make_rag().ask("lru_cache cache")
    assert [i for i, _ in r.stages.bm25] == [0]
    assert r.stages.dense[0][0] == 0 and r.stages.fused[0][0] == 0
    assert r.stages.reranked[0][0] == 2  # 'sorting' is the only text with the word 'best'
    assert [h.chunk["page"] for h in r.hits] == ["library/sorting", "library/functools"]
    assert set(r.stages.ms) == {"bm25", "dense", "fuse", "rerank", "total"}


def test_retrieve_only_never_invents_an_answer():
    r = make_rag().ask("cache?")
    assert r.generation is None and show_answer(r) == "No answer was generated (retrieve-only mode)."


def test_answer_uses_the_reranked_passages_as_sources():
    rag = make_rag("Sorted by key [1].")
    r = rag.ask("lru_cache cache")
    assert rag.provider.seen == r.messages
    assert [h.chunk["page"] for h in r.cited] == ["library/sorting"]


def test_missing_citation_and_insufficient_context_are_reported():
    assert "do not exist" in show_answer(make_rag("It caches [9].").ask("cache?"))
    assert "Sources: none" in show_answer(make_rag(INSUFFICIENT).ask("cache?"))


def test_trace_shows_every_list_separately():
    rag = make_rag("It caches results [1].")
    text = trace_text(rag, rag.ask("lru_cache cache"))
    for stage in ("1. Processing", "2. Indexing", "3a. BM25", "3b. Dense", "3c. Reciprocal Rank Fusion",
                  "3d. Cross-encoder", "4. Prompt", "5. Answer"):
        assert stage in text
    assert "fused #" in text and "sent to the model" in text
