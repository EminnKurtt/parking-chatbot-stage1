"""Evaluation of the RAG system: retrieval accuracy and latency.

Retrieval accuracy: for every labelled question in `dataset.json` the
retriever's top-K document ids are compared with the relevant ids
(Recall@K and Precision@K, averaged over the dataset).

Performance: latency of retrieval alone and of a full chatbot answer
(guardrails + extraction + retrieval + LLM), reported as p50/p95/max.

Needs OPENAI_API_KEY (real embeddings and LLM). Run from the repo root:
    python -m evaluation.evaluate_rag
Writes evaluation/report.md and evaluation/report.json.
"""
import json
import statistics
import time
from datetime import datetime
from pathlib import Path

from core.config import settings
from core.rag_agent import ParkingRAGAgent
from evaluation.metrics import percentile, precision_at_k, recall_at_k

HERE = Path(__file__).parent


def load_dataset() -> list[dict]:
    return json.loads((HERE / "dataset.json").read_text(encoding="utf-8"))


def retrieval_scores(agent: ParkingRAGAgent, dataset: list[dict], k: int) -> dict:
    retriever = agent.vector_db.get_static_retriever(k=k)
    recalls, precisions = [], []
    for item in dataset:
        ids = [doc.metadata["id"] for doc in retriever.invoke(item["question"])]
        recalls.append(recall_at_k(ids, item["relevant_ids"], k))
        precisions.append(precision_at_k(ids, item["relevant_ids"], k))
    return {"k": k, "recall": statistics.mean(recalls), "precision": statistics.mean(precisions)}


def timed(fn, inputs: list[str]) -> list[float]:
    durations = []
    for value in inputs:
        start = time.perf_counter()
        fn(value)
        durations.append((time.perf_counter() - start) * 1000)
    return durations


def latency_summary(durations_ms: list[float]) -> dict:
    return {
        "n": len(durations_ms),
        "p50_ms": round(percentile(durations_ms, 50), 1),
        "p95_ms": round(percentile(durations_ms, 95), 1),
        "max_ms": round(max(durations_ms), 1),
    }


def write_report(report: dict) -> None:
    (HERE / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = [
        "# RAG Evaluation Report",
        "",
        f"Generated: {report['generated']} · model: `{report['model']}` · dataset: {report['questions']} labelled questions",
        "",
        "## Retrieval accuracy",
        "",
        "| K | Recall@K | Precision@K |",
        "|---|---|---|",
    ]
    for row in report["retrieval"]:
        lines.append(f"| {row['k']} | {row['recall']:.2f} | {row['precision']:.2f} |")
    lines += [
        "",
        "Precision@K is bounded by the number of relevant documents per question "
        "(most questions have exactly one, so the maximum Precision@2 is about 0.5).",
        "",
        "## Latency",
        "",
        "| Operation | n | p50 (ms) | p95 (ms) | max (ms) |",
        "|---|---|---|---|---|",
    ]
    for name, row in report["latency"].items():
        lines.append(f"| {name} | {row['n']} | {row['p50_ms']} | {row['p95_ms']} | {row['max_ms']} |")
    lines += ["", "Full-answer latency is dominated by the OpenAI API calls (extraction + answer)."]
    (HERE / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(k_values=(2, 3), n_latency: int = 10) -> dict:
    agent = ParkingRAGAgent()
    dataset = load_dataset()
    questions = [item["question"] for item in dataset][:n_latency]
    retriever = agent.vector_db.get_static_retriever()
    report = {
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "model": settings.OPENAI_MODEL,
        "questions": len(dataset),
        "retrieval": [retrieval_scores(agent, dataset, k) for k in k_values],
        "latency": {
            "retrieval": latency_summary(timed(retriever.invoke, questions)),
            "full answer (/chat)": latency_summary(timed(agent.chat, questions)),
        },
    }
    write_report(report)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
