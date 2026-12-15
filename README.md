# RAG B: Hybrid with Reranking

A question-answering system over 30 pages of the official Python 3.13 documentation. It searches by keyword and by meaning at the same time, merges the two result lists, and has a second model re-check the best candidates. A language model then answers from the top 5 passages only, with sources.

This is a multi-stage form of Retrieval-Augmented Generation (RAG). A companion project, [RAG A: Standard Vector](https://github.com/mudasiryasin/rag-standard-vector), uses the same documents, chunks, embedding model, prompt and language model, so the two differ only in how they retrieve.

## How it works

```mermaid
flowchart LR
    subgraph Offline["Build once"]
        A[30 web pages] --> B[Clean text blocks] --> C[874 chunks]
        C --> D[Embedding model] --> E[(Vector index)]
        C --> K[(BM25 keyword index)]
    end
    subgraph Online["For each question"]
        Q[Question] --> S1[BM25 top 20]
        Q --> S2[Dense top 20]
        K --> S1
        E --> S2
        S1 --> R[Rank fusion, top 20]
        S2 --> R
        R --> X[Cross-encoder reranking, top 5]
        X --> H[Prompt with numbered passages] --> I[Language model] --> J[Answer and sources]
    end
```

| Stage | What happens | Code |
|---|---|---|
| Processing | Pages are cleaned and split along headings into chunks of about 350 tokens. Each chunk keeps its page, section and link | `chunking.py` |
| Indexing | A local model turns each chunk into 384 numbers (a vector) stored in FAISS. A BM25 index records which words are in each chunk | `embedding.py`, `index.py`, `bm25.py` |
| Retrieval 1: search | BM25 and vector search run in parallel and return up to 20 chunks each | `bm25.py`, `index.py` |
| Retrieval 2: fusion | Reciprocal Rank Fusion merges the lists. Each list adds 1 / (60 + rank) to a chunk's score | `fusion.py` |
| Retrieval 3: reranking | A cross-encoder reads the question together with each of the 20 candidates, scores them, and the best 5 are kept | `rerank.py` |
| Generation | The model receives the 5 numbered passages and must answer only from them, cite them, or say the context is insufficient | `prompt.py`, `llm.py` |

**Identifiers stay intact.** The keyword tokenizer keeps names such as `lru_cache` whole. A dotted name also matches in part, so `Path.mkdir` in a question finds `pathlib.Path.mkdir` in the documents.

**Why fuse by rank?** BM25 scores and cosine similarities are on different scales, so adding them directly would let one dominate. Ranks can be compared fairly.

## How it differs from RAG A

| | RAG A: Standard Vector | RAG B: Hybrid with Reranking |
|---|---|---|
| Indexes | Vectors | Vectors and BM25 keywords |
| Matches on | Meaning | Meaning and exact words |
| Retrieval steps | One | Three: search, fuse, rerank |
| Final order decided by | Similarity of two separately made vectors | A model that reads the question and passage together |
| Local models | One | Two |

**Trade-offs expected before testing** (the first one did not show up in our evaluation; see [Results](#results)):

- **Better** at exact terms such as function names, and at putting the best passage first.
- **Slower.** Retrieval took about 5 seconds per question on an old 2-core laptop, almost all of it reranking. Vector search alone took about 0.05 seconds.
- **More complex.** There are more parts to configure, test and maintain.

## Setup

You need [uv](https://docs.astral.sh/uv/) and internet access. uv installs Python 3.13 if it is missing. A GPU is not needed.

```text
git clone https://github.com/mudasiryasin/rag-hybrid-reranking.git
cd rag-hybrid-reranking
uv sync
```

To get generated answers, create a free key at <https://console.groq.com/keys>, copy `.env.example` to `.env`, and add the key there:

```text
GROQ_API_KEY=your-key
```

Git ignores `.env`, so never commit the key anywhere else. The program also looks for `.env` in the parent folder. **Without a key it still runs in retrieve-only mode:** it shows the passages it found and says that no answer was generated.

## Run

```text
uv run rag-hybrid ask "What happens when functools.lru_cache is used with maxsize=None?"
```

The first run downloads the embedding model (about 67 MB) and the reranker (about 91 MB) into `models/`.

| Command | Purpose |
|---|---|
| `uv run rag-hybrid ask "..."` | Answer a question with sources |
| `uv run rag-hybrid ask "..." --retrieve-only` | Show the passages without calling the language model |
| `uv run rag-hybrid trace "..."` | Show every stage: processing, indexing, the BM25, dense, fused and reranked lists with scores, full prompt, answer |
| `uv run rag-hybrid trace "..." --save out.md` | Also save the trace to a file |
| `uv run rag-hybrid check-index` | Check that the saved vector index matches the documents |
| `uv run rag-hybrid build-index` | Chunk and embed everything again |

Add `--backend numpy` to `ask` or `trace` to search vectors without FAISS. Results are the same, because both compare the question with every vector.

A prebuilt vector index is included, because building takes about 10 minutes on an old 2-core laptop. It is the same index as in RAG A. The program refuses an index that does not match the corpus checksum, the embedding model or its own vectors. The BM25 index is rebuilt from the chunks at each start, so it cannot be out of date.

Real saved runs are in [`examples/`](examples/):

- `q01-lru-cache.md`: an answered question.
- `q11-unanswerable.md`: a question the documents cannot answer.
- `reranking-changes-order.md`: a retrieve-only run in which reranking moves the third fused result to first place.

## Results

Both systems answered the same 12 frozen questions with the same language model. The full results are in [`results/`](results/), starting with [`FINDINGS.md`](results/FINDINGS.md).

| Measure | RAG A: Standard Vector | RAG B: Hybrid with Reranking |
|---|---|---|
| Section hit@1 | 100% | 90% |
| Section MRR | 1.000 | 0.933 |
| Evidence hit@5 | 100% | 90% |
| Evidence MRR | 0.933 | 0.900 |
| Answers correct (AI-assisted check) | 10/10 | 10/10 |
| Unanswerable questions declined | 2/2 | 2/2 |
| Median retrieval time | 46 ms | 5.03 s |

**RAG B did not beat RAG A on this small test.** The documents are well organised, and vector search alone already found the right section first every time. With only 10 answerable questions, one question changes a hit rate by 10 points.

## Test

```text
uv run pytest -rs
```

The tests use fake models and a mocked Groq client, so they need no key or network. Two kinds can be skipped:

- Two tests need the local model files. Run `ask` once to download them.
- The test that makes a real Groq request runs only with `RUN_API_TESTS=1`.

[`TESTING.md`](TESTING.md) records what was checked and what was not.

## Dependencies

Exact versions are pinned in `pyproject.toml` and `uv.lock`.

| Package | Use |
|---|---|
| fastembed, onnxruntime, tokenizers | Run the embedding model and the reranker locally on the CPU |
| huggingface-hub | Download the two models |
| faiss-cpu | Vector search (NumPy is the fallback) |
| rank-bm25 | Keyword search |
| numpy | Vectors |
| groq | Official client for the language model |
| python-dotenv | Read `.env` |
| pytest | Tests |
| beautifulsoup4 | Only to clean the web pages again |

## Models

**Embeddings: `BAAI/bge-small-en-v1.5`**, and **reranking: `Xenova/ms-marco-MiniLM-L-6-v2`.** Both are small and run on an ordinary CPU. The exact revisions and file checksums are pinned in `config.toml`.

**Answers: `openai/gpt-oss-120b` on GroqCloud.** The first choice was `llama-3.3-70b-versatile`, but Groq shut it down for free and developer accounts on 2026-08-16 and it was not available to our key. Groq's [deprecations page](https://console.groq.com/docs/deprecations) recommends `gpt-oss-120b` as a replacement, and it is listed as a production model.

Settings are fixed in `config.toml`: temperature 0, a fixed seed and low reasoning effort. These reduce variation, but identical answers are not guaranteed.

**Rate limits:** our key allowed 100 requests a day and 8,000 tokens a minute. If Groq answers "too many requests" (429), the program waits for the time the server gives, or otherwise for an increasing, partly random delay. It gives up after 5 retries.

**Another provider:** add a class with a `generate` method to `PROVIDERS` in `llm.py`, then change `provider` in `config.toml`.

## Project layout

```text
config.toml      every setting that affects results
src/rag_hybrid   the program
corpus/          documents, clean text, chunks and checksums
index/           prebuilt vector index
eval/            12 evaluation questions, frozen before this system was built
examples/        traces of real runs
results/         evaluation of both systems
tests/           automated tests
```

## Documents and licence

The documents are pages of the Python 3.13.18 documentation, Copyright © 2001-2024 Python Software Foundation, used under the PSF License Version 2. See [`SOURCES.md`](SOURCES.md) for every link and the changes made, and [`LICENSE-PYTHON-DOCS.txt`](LICENSE-PYTHON-DOCS.txt) for the licence. This project is not affiliated with the Python Software Foundation.
