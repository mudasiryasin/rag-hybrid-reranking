"""Command line: build-index, check-index, ask, trace."""
import argparse
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

from .bm25 import tokenize
from .chunking import read_jsonl
from .config import ROOT, load_config
from .index import load_index
from .llm import MissingKey, make_provider
from .pipeline import HybridRAG, Ranked, Result, build_index, load_chunks

NO_ANSWER = "No answer was generated (retrieve-only mode)."


def show_hits(r: Result) -> str:
    return "\n".join(f"  {h.rank}. {h.score:8.4f}  {h.chunk['id']:<40} {', '.join(h.chunk['sections'])}" for h in r.hits)


def show_answer(r: Result) -> str:
    if not r.generation:
        return NO_ANSWER
    lines = [r.generation.text, ""]
    if r.insufficient:
        lines.append("Sources: none (the context was insufficient)")
    elif r.cited:
        lines.append("Sources cited:")
        lines += [f"  [{h.rank}] {' > '.join(h.chunk['section_path'])}\n      {h.chunk['url']}" for h in r.cited]
    else:
        lines.append("Sources cited: none. Treat this answer with caution.")
    if r.bad_citations:
        lines.append(f"Warning: the answer cites passages that do not exist: {r.bad_citations}")
    return "\n".join(lines)


def show_list(rag: HybridRAG, ranked: Ranked, note=lambda i: "") -> list[str]:
    rows = [f"{rank:>4}. {score:9.4f}  {rag.chunks[i]['id']:<40} {note(i)}".rstrip() for rank, (i, score) in enumerate(ranked, 1)]
    return rows or ["  (none)"]


def stage_lists(rag: HybridRAG, r: Result) -> list[str]:
    s, cfg = r.stages, rag.cfg["retrieval"]
    place = {name: {i: n for n, (i, _) in enumerate(getattr(s, name), 1)} for name in ("bm25", "dense", "fused")}

    def origin(i: int) -> str:
        return f"BM25 #{place['bm25'].get(i, '-')}, dense #{place['dense'].get(i, '-')}"

    def move(i: int) -> str:
        was, now = place["fused"][i], [j for j, _ in s.reranked].index(i) + 1
        change = "same" if was == now else f"{'up' if now < was else 'down'} {abs(was - now)}"
        return f"fused #{was} ({change})" + ("  -> sent to the model" if now <= cfg["top_k"] else "")

    def section(title: str, rows: list[str]) -> list[str]:
        return [f"### {title}", "", "```text", *rows, "```", ""]

    return (
        section(f"3a. BM25 keyword search, top {cfg['bm25_k']} ({s.ms['bm25']:.0f} ms)",
                [f"question tokens: {tokenize(r.question)}", "", *show_list(rag, s.bm25)])
        + section(f"3b. Dense vector search, top {cfg['dense_k']} ({s.ms['dense']:.0f} ms, in parallel with 3a)",
                  ["score = cosine similarity", "", *show_list(rag, s.dense)])
        + section(f"3c. Reciprocal Rank Fusion, k = {cfg['rrf_k']}, top {cfg['fused_k']}",
                  [f"score = sum of 1 / ({cfg['rrf_k']} + rank)", "", *show_list(rag, s.fused, origin)])
        + section(f"3d. Cross-encoder reranking ({s.ms['rerank'] / 1000:.1f} s)",
                  ["score = relevance logit, higher is better", "", *show_list(rag, s.reranked, move)]))


def trace_text(rag: HybridRAG, r: Result) -> str:
    cfg, chunks, index = rag.cfg, rag.chunks, rag.index
    blocks = read_jsonl(ROOT / cfg["corpus"]["blocks"])
    tokens = [c["tokens"] for c in chunks]
    page = r.hits[0].chunk["page"]
    kinds = Counter(b["kind"] for b in blocks if b["page"] == page)
    g, gen = r.generation, cfg["generation"]
    out = [
        "# Pipeline trace: RAG B, Hybrid with Reranking", "",
        f"Question: **{r.question}**", "",
        "## 1. Processing", "", "```text",
        f"{len({b['page'] for b in blocks})} pages -> {len(blocks)} clean blocks -> {len(chunks)} chunks",
        f"chunk tokens: min {min(tokens)}, mean {sum(tokens) / len(tokens):.1f}, max {max(tokens)}",
        f"example, {page}: {sum(kinds.values())} blocks {dict(kinds)} -> {sum(c['page'] == page for c in chunks)} chunks",
        f"chunks sha256: {cfg['corpus']['chunks_sha256']}", "```", "",
        "## 2. Indexing", "", "```text",
        f"dense index: {index.backend}, {len(index.vectors)} vectors x {index.vectors.shape[1]}, {index.meta['metric']}",
        f"embedding model: {cfg['embedding']['model']} @ {cfg['embedding']['revision'][:8]}",
        f"keyword index: BM25 over {len(rag.bm25.bm25.doc_len)} chunks, {len(rag.bm25.bm25.idf)} different terms",
        f"reranker: {cfg['reranker']['model']} @ {cfg['reranker']['revision'][:8]}",
        "dense index matches the corpus checksum: yes", "```", "",
        "## 3. Retrieval", "", f"Total retrieval time: {r.stages.ms['total'] / 1000:.1f} s", "",
        *stage_lists(rag, r),
        "## 4. Prompt", "", "~~~~text"]
    for m in r.messages:
        out += [f"--- {m['role']} ---", m["content"], ""]
    out += ["~~~~", "", "## 5. Answer", "", "~~~~text", show_answer(r), "~~~~"]
    if g:
        out += ["", "```text",
                f"model {g.model}, temperature {gen['temperature']}, seed {gen['seed']}, "
                f"reasoning effort {gen['reasoning_effort']}",
                f"latency {g.latency_s:.2f} s, requests {g.requests}, tokens {g.usage['prompt_tokens']} in / "
                f"{g.usage['completion_tokens']} out, finish: {g.usage['finish_reason']}",
                f"requests left today: {g.limits.get('x-ratelimit-remaining-requests', 'unknown')}", "```"]
    return "\n".join(out) + "\n"


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="rag-hybrid", description="Hybrid RAG with reranking over the Python 3.13 docs.")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("build-index", help="chunk and embed the corpus (slow; a prebuilt index is included)")
    sub.add_parser("check-index", help="check that the saved index matches the corpus")
    for name, text in (("ask", "answer a question with sources"), ("trace", "show every pipeline stage")):
        s = sub.add_parser(name, help=text)
        s.add_argument("question")
        s.add_argument("--retrieve-only", action="store_true", help="do not call the language model")
        s.add_argument("--backend", choices=["auto", "faiss", "numpy"], help="vector search backend")
        if name == "trace":
            s.add_argument("--save", type=Path, help="also write the trace to this Markdown file")
    return p.parse_args(argv)


def answer(cfg: dict, a: argparse.Namespace) -> None:
    provider = None
    if not a.retrieve_only:
        try:
            provider = make_provider(cfg)
        except MissingKey as e:
            print(f"Note: {e}\nContinuing in retrieve-only mode.\n", file=sys.stderr)
    rag = HybridRAG.load(cfg, provider, a.backend)
    result = rag.ask(a.question)
    if a.command == "ask":
        print(f"Passages after reranking:\n{show_hits(result)}\n\n{show_answer(result)}")
        return
    text = trace_text(rag, result)
    print(text)
    if a.save:
        a.save.parent.mkdir(parents=True, exist_ok=True)
        a.save.write_text(f"<!-- Output of a real run, {datetime.now():%Y-%m-%d %H:%M} -->\n{text}",
                          encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    a, cfg = parse_args(argv), load_config()
    try:
        if a.command == "build-index":
            build_index(cfg)
        elif a.command == "check-index":
            chunks, digest = load_chunks(cfg)
            index = load_index(ROOT / cfg["index"]["dir"], digest, cfg["embedding"], cfg["index"]["backend"])
            print(f"OK: {len(index.vectors)} vectors match {len(chunks)} chunks, checksum {digest}")
        else:
            answer(cfg, a)
    except RuntimeError as e:  # includes IndexMismatch and GenerationError
        print(f"Error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
