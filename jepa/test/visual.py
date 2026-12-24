from utils import plot_confusion_matrix, plot_bar, plot_roc_curve, plot_pr_curve


def visualize(
        metrics: dict,
        train_set_info: str,
        test_set_info: str,
        path: str,
):
    plot_confusion_matrix(
        {head: values["confusion_matrix"] for head, values in metrics.items()},
        f"Confusion Matrix (Train: {train_set_info}, Test: {test_set_info})",
        path,
        (train_set_info, test_set_info),
    )

    plot_bar(
        tuple({k: v[k] * 100 for k in ["accuracy", "f1", "recall", "precision"]} for v in metrics.values()),
        f"Evaluation Metrics (Train: {train_set_info}, Test: {test_set_info})",
        path,
        (train_set_info, test_set_info),
        tuple(metrics.keys()),
    )
    plot_roc_curve(
        tuple(tuple(m[k] for k in ["false_positive_rate", "true_positive_rate"]) for m in metrics.values()),
        f"ROC Curve (Train: {train_set_info}, Test: {test_set_info})",
        path,
        (train_set_info, test_set_info),
        tuple(metrics.keys())
    )
    plot_pr_curve(
        tuple(tuple(m[k] for k in ["recall_curve", "precision_curve"]) for m in metrics.values()),
        f"Precision-Recall Curve (Train: {train_set_info}, Test: {test_set_info})",
        path,
        (train_set_info, test_set_info),
        tuple(metrics.keys()),
        tuple(m['pr_auc'] for m in metrics.values()),
        next(iter(metrics.values()))["prevalence"]
    )


def visualize_all(results: dict[str, dict], path: str) -> None:
    for pair, metrics in results.items():
        train_year, test_year = pair.split("_")
        visualize(metrics, train_year, test_year, path)
