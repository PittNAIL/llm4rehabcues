"""Check compute_metrics against the aggregate results reported in the paper.

Uses only the published Qwen-2.5-7B LoRA confusion matrix (balanced training).
Needs scikit-learn; no GPU, model or clinical data. Run from any directory:

    python tests/test_metrics.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from Arisecare_qwen_lora import LABELS, TEST_COUNTS, compute_metrics

# Rows: gold standard. Columns: predicted. Order: DIRECTED, GUIDED, NONE.
CONFUSION_MATRIX = [
    [138, 8, 9],
    [75, 451, 26],
    [64, 56, 807],
]
REPORTED = {
    "accuracy": 0.8543,
    "macro_f1": 0.7989,
    "macro_precision": 0.7775,
    "macro_recall": 0.8593,
}


def test_reported_metrics():
    y_true, y_pred = [], []
    for gold, row in zip(LABELS, CONFUSION_MATRIX):
        for predicted, count in zip(LABELS, row):
            y_true += [gold] * count
            y_pred += [predicted] * count

    metrics = compute_metrics(y_true, y_pred)
    assert metrics["confusion_matrix"] == CONFUSION_MATRIX
    for label in LABELS:
        assert metrics["class_metrics"][label]["support"] == TEST_COUNTS[label]
    for name, value in REPORTED.items():
        assert round(metrics[name], 4) == value, (name, metrics[name])


if __name__ == "__main__":
    test_reported_metrics()
    print("Metrics match the reported Qwen-2.5-7B LoRA results.")
