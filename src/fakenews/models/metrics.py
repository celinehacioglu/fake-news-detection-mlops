"""
This file calculates the accuracy, precision, recall, F1, and macro F1 metrics, which measure how
well the model performs.
If the model also provides probability scores, it calculates the ROC-AUC as well. Fake news is
treated as the positive class.
The same function is used for both training and evaluation, ensuring that all results are measured
consistently.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(y_true, y_pred, y_score=None) -> dict[str, float]:

    y_pred = np.asarray(y_pred).astype(int)
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }
    if y_score is not None and len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = roc_auc_score(y_true, y_score)
    return {name: round(float(value), 4) for name, value in metrics.items()}
