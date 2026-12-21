"""Training-free checks for archived out-of-fold predictions."""
import numpy as np
from sklearn.metrics import f1_score, mean_absolute_error


def score_predictions(frame, labels, fold, task):
    """Validate ordered test keys and targets against a prepared fold before scoring."""
    rows = fold.test_rows
    for name, expected in (("row", rows), ("sample_id", labels.sample_id.to_numpy()[rows]),
                           ("window_idx", labels.window_idx.to_numpy()[rows]),
                           ("y_true", fold.test_y)):
        if not np.array_equal(frame[name].to_numpy(), expected):
            raise ValueError(f"Incorrect test alignment: {name}")
    pred = frame.y_pred.to_numpy()
    if not np.isfinite(pred).all():
        raise ValueError("Non-finite predictions")
    if task == "FL":
        return float(mean_absolute_error(fold.test_y, pred))
    classes = {"FD": 2, "FC": 11, "FLI": 4}[task]
    if not np.isin(pred, np.arange(classes)).all():
        raise ValueError("Unexpected predicted class")
    return float(f1_score(fold.test_y, pred, average="macro", zero_division=0))


def macro_scores(matrix):
    """Return macro precision, recall and F1 from counts (true rows, predicted columns)."""
    m = np.asarray(matrix)
    if (m.ndim != 2 or m.shape[0] != m.shape[1] or m.dtype.kind not in "iu"
            or np.any(m < 0) or not m.any()):
        raise ValueError("Expected a nonempty square matrix of nonnegative counts")
    actual, predicted = m.sum(axis=1), m.sum(axis=0)
    active = actual + predicted > 0
    hits = np.diag(m).astype(float)
    return np.array([np.divide(x, n, out=np.zeros_like(hits), where=n > 0)[active].mean()
                     for x, n in ((hits, predicted), (hits, actual), (2 * hits, actual + predicted))])
