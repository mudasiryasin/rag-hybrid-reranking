"""Reciprocal Rank Fusion (RRF)."""


def rrf(rankings: list[list[int]], k: int, top: int) -> list[tuple[int, float]]:
    """Merge ranked lists of chunk positions. Each list adds 1 / (k + rank) to a chunk's score.

    Only ranks are used, because BM25 and cosine scores are on different scales.
    Ties go to the chunk with the better single rank, then to the earlier position.
    """
    scores: dict[int, float] = {}
    best: dict[int, int] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0.0) + 1 / (k + rank)
            best[item] = min(best.get(item, rank), rank)
    order = sorted(scores, key=lambda i: (-scores[i], best[i], i))
    return [(i, scores[i]) for i in order[:top]]
