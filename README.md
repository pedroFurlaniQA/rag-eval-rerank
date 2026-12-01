# rag-eval-rerank

A RAG pipeline that measures itself: dense retrieval, cross-encoder re-ranking, and an
evaluation harness that reports how much the re-ranker actually helps.

## Results

30 labelled questions over an 8-document corpus (37 chunks). The first stage retrieves the
top 20 chunks; the cross-encoder re-ranks them and keeps the top 5.

| Pipeline            | Hit@1 | Recall@5 | MRR@5 | nDCG@5 |
|---------------------|-------|----------|-------|--------|
| Dense only          | 0.767 | 0.967    | 0.861 | 0.883  |
| Dense + re-ranking  | 0.933 | 1.000    | 0.967 | 0.975  |

First-stage Recall@20 is 1.000, so every miss in the dense-only row is a ranking problem,
not a recall problem, which is exactly what a re-ranker can fix. It moves the right chunk
to position 1 for 5 more questions out of 30.

The corpus is small and synthetic, so read these numbers as a working demonstration of the
method, not as a benchmark. Reproduce them with `python -m rag ingest` and `python -m rag eval`.

## Architecture

```
docs -> chunk -> embed -> Chroma
                            |
query -> embed -> top-20 ---+--> cross-encoder re-rank -> top-5 -> LLM answer with citations
                    |                    |
                    +---- evaluate: Hit@1 / Recall@k / MRR / nDCG, with and without re-ranking
```

| Stage      | Choice                                   | Module              |
|------------|------------------------------------------|---------------------|
| Chunking   | 400-character windows, 80 overlap        | `src/rag/ingest.py` |
| Embeddings | `all-MiniLM-L6-v2`, normalized           | `src/rag/models.py` |
| Store      | Chroma, cosine distance, persisted       | `src/rag/store.py`  |
| Re-ranking | `ms-marco-MiniLM-L-6-v2` cross-encoder   | `src/rag/rerank.py` |
| Generation | Any LiteLLM model, answers cite chunk ids | `src/rag/generate.py` |
| Evaluation | Metrics and comparison runner            | `src/rag/evaluate.py` |

## How the evaluation works

Each row in `eval/questions.jsonl` labels a question with the sentence that answers it:

```json
{"question": "How often do API keys have to be rotated?", "source": "security.md", "evidence": "rotated every 90 days"}
```

A chunk counts as relevant when it contains that evidence. Labelling by evidence instead of
chunk id means the labels stay valid when the chunk size or overlap changes, so chunking
strategies can be compared on the same dataset. `tests/test_dataset.py` fails if any
evidence is missing from, or ambiguous in, its source document.

The corpus in `data/docs` is the handbook of a fictional company, so the model cannot
answer from prior knowledge.

## Quickstart

```
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
pytest

python -m rag ingest
python -m rag eval
```

`ingest` and `eval` run fully locally; the first run downloads the two small models from
Hugging Face. Asking questions needs an LLM:

```
copy .env.example .env
python -m rag ask "How often do API keys have to be rotated?"
```

Set `LLM_MODEL` in `.env` to any LiteLLM model string (Anthropic, OpenAI, Ollama, ...) and
add the matching API key.

## Roadmap

- [x] Retrieval metrics (Hit@k, Recall@k, MRR, nDCG@k) with tests
- [x] Chunking with overlap and stable chunk ids
- [x] Dense retrieval with Chroma
- [x] Cross-encoder re-ranking
- [x] Labelled eval set and comparison runner
- [x] CLI: `ingest`, `ask`, `eval`
- [ ] Answer faithfulness check with an LLM judge
- [ ] Hybrid retrieval (BM25 + dense) as a third row in the results table
- [ ] Larger, real-world corpus
# rag-eval-rerank
