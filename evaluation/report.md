# RAG Evaluation Report

Generated: 2026-12-12 15:13 · model: `gpt-4o-mini` · dataset: 16 labelled questions

## Retrieval accuracy

| K | Recall@K | Precision@K |
|---|---|---|
| 2 | 1.00 | 0.56 |
| 3 | 1.00 | 0.38 |

Precision@K is bounded by the number of relevant documents per question (most questions have exactly one, so the maximum Precision@2 is about 0.5).

## Latency

| Operation | n | p50 (ms) | p95 (ms) | max (ms) |
|---|---|---|---|---|
| retrieval | 10 | 210.2 | 221.1 | 222.9 |
| full answer (/chat) | 10 | 2239.9 | 3696.0 | 4386.6 |

Full-answer latency is dominated by the OpenAI API calls (extraction + answer).
