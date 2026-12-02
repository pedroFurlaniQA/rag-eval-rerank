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

### Abstention

A RAG system that always answers will answer confidently from the wrong chunk. `ask`
abstains, without calling the LLM, when the best re-ranked chunk scores below
`ABSTAIN_MIN_SCORE`. `eval` calibrates that threshold on the 30 answerable questions plus
15 in `eval/unanswerable.jsonl` that the corpus does not answer:

| Threshold | Answerable answered | Unanswerable answered |
|-----------|---------------------|-----------------------|
| none      | 1.000               | 1.000                 |
| 1.86      | 0.967               | 0.200                 |

The gate catches all 5 off-topic questions ("Where is the company headquartered?") and 7 of
the 10 near-misses. The 3 it lets through are near-misses that share most of their words
with a real passage ("How often must SSH keys be rotated?" vs. the API key rotation rule).
A relevance score cannot tell those apart, so they fall to the second line of defence: the
prompt makes the model reply exactly "I don't know." when the context lacks the answer, and
the trace records whether that happened. The one answerable question it blocks is a
paraphrase ("text message codes" for "SMS codes"), a vocabulary gap that hybrid retrieval
or query rewriting would target.

With 45 questions the threshold is a rough calibration; re-run `eval` after changing the
corpus, chunking or re-ranker.

### Traces

Every `ask` appends one JSON line to `traces/<date>.jsonl`: the first-stage candidates and
their scores, the chunks sent to the LLM, the answer, the chunk ids it cited (and any cited
id that was not in the context), whether and why it abstained, and the time each stage took.
That is what tells a retrieval failure (the right chunk is not in `context`) from a
generation failure (it is, and the answer is still wrong). Timings of the first call in a
process include loading the models.

## Architecture

```
docs -> chunk -> embed -> Chroma
                            |
query -> embed -> top-20 ---+--> cross-encoder re-rank -> top-5 -> score gate -> LLM answer with citations
                    |                    |                              |
                    |                    |                              +---- trace: traces/<date>.jsonl
                    +---- evaluate: Hit@1 / Recall@k / MRR / nDCG, with and without re-ranking,
                          and coverage vs. false answers for each abstention threshold
```

| Stage      | Choice                                   | Module              |
|------------|------------------------------------------|---------------------|
| Chunking   | 400-character windows, 80 overlap        | `src/rag/ingest.py` |
| Embeddings | `all-MiniLM-L6-v2`, normalized           | `src/rag/models.py` |
| Store      | Chroma, cosine distance, persisted       | `src/rag/store.py`  |
| Re-ranking | `ms-marco-MiniLM-L-6-v2` cross-encoder   | `src/rag/rerank.py` |
| Generation | Any LiteLLM model, answers cite chunk ids | `src/rag/generate.py` |
| Abstention | Re-ranker score gate + exact "I don't know." reply | `src/rag/pipeline.py` |
| Tracing    | One JSON line per question               | `src/rag/trace.py`  |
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
- [x] Per-question traces (candidates, context, answer, citations, stage timings)
- [x] Abstention gate calibrated on unanswerable questions
- [ ] Answer faithfulness check with an LLM judge
- [ ] Hybrid retrieval (BM25 + dense) as a third row in the results table
- [ ] Larger, real-world corpus
# rag-eval-rerank
