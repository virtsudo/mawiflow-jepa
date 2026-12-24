from sklearn.metrics import f1_score, recall_score, precision_score, precision_recall_curve, roc_curve
from sklearn.metrics import confusion_matrix, accuracy_score, roc_auc_score, average_precision_score
import numpy as np


def compute_metrics(scores: np.ndarray, labels: np.ndarray, threshold: float = 0.5) -> dict:
    predicts = (scores >= threshold).astype(np.int64)

    fpr, tpr, _ = roc_curve(labels, scores)
    precision_curve, recall_curve, _ = precision_recall_curve(labels, scores)

    return {
        "accuracy": accuracy_score(labels, predicts),
        "f1": f1_score(labels, predicts, zero_division=0.0),
        "recall": recall_score(labels, predicts, zero_division=0.0),
        "precision": precision_score(labels, predicts, zero_division=0.0),
        "auc": roc_auc_score(labels, scores),
        "pr_auc": average_precision_score(labels, scores),
        "confusion_matrix": confusion_matrix(labels, predicts),
        "false_positive_rate": fpr,
        "true_positive_rate": tpr,
        "precision_curve": precision_curve,
        "recall_curve": recall_curve,
        "prevalence": float(np.mean(labels))
    }


def compute_all(scores: dict[str, np.ndarray], labels: np.ndarray, threshold: float = 0.5) -> dict[str, dict]:
    return {head: compute_metrics(s, labels, threshold) for head, s in scores.items()}
