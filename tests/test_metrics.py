import pytest

from evaluation.metrics import percentile, precision_at_k, recall_at_k


def test_recall_at_k():
    assert recall_at_k(["a", "b", "c"], ["a", "x"], 2) == 0.5
    assert recall_at_k(["a", "x"], ["a", "x"], 2) == 1.0


def test_precision_at_k():
    assert precision_at_k(["a", "b", "c"], ["a", "x"], 2) == 0.5
    assert precision_at_k(["a", "x", "c"], ["a", "x"], 3) == pytest.approx(2 / 3)


def test_percentile():
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile(list(range(1, 101)), 95) == pytest.approx(95.05)
    assert percentile([7], 95) == 7


def test_empty_relevant_is_zero_not_error():
    assert recall_at_k(["a"], [], 2) == 0.0
    assert precision_at_k([], ["a"], 2) == 0.0
