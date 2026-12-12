"""Retrieval quality and latency metrics used by the evaluation script."""
import math


def recall_at_k(retrieved: list[str], relevant: list[str], k: int) -> float:
    """Share of the relevant documents found in the top-k results."""
    if not relevant:
        return 0.0
    hits = len(set(retrieved[:k]) & set(relevant))
    return hits / len(set(relevant))


def precision_at_k(retrieved: list[str], relevant: list[str], k: int) -> float:
    """Share of the top-k results that are relevant."""
    if k <= 0 or not retrieved:
        return 0.0
    hits = len(set(retrieved[:k]) & set(relevant))
    return hits / k


def percentile(values: list[float], p: float) -> float:
    """p-th percentile with linear interpolation between closest ranks."""
    ordered = sorted(values)
    if not ordered:
        raise ValueError("no values")
    rank = (len(ordered) - 1) * p / 100
    low, high = math.floor(rank), math.ceil(rank)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)
