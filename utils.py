from psutil import cpu_percent, virtual_memory, swap_memory
from subprocess import check_output, CalledProcessError
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from collections.abc import Sequence
from xgboost import XGBClassifier
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datetime import datetime
import polars as pl
import numpy as np
import math
import os
import re


def get_system_usage() -> dict[str, int | None]:
    stat: dict[str, int | None] = {
        "cpu": int(cpu_percent(interval=0.1)),
        "ram": int(virtual_memory().percent),
        "swap": int(swap_memory().percent)
    }
    try:
        used, total = [float(x.strip()) for x in check_output(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"], text=True).strip().splitlines()[0].split(",")]
        stat["gpu"] = int(100 * used / total) if total > 0 else 0
    except (FileNotFoundError, CalledProcessError, IndexError, ValueError):
        stat["gpu"] = None
    return stat

def log(level: str, message: str, start: str = "", end: str = ""):
    try:
        sys_info = get_system_usage()
        print(f"{start}>>> [{level}] {datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]} - {message}")
        print(f">>> [SYSTEM] {datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]} - CPU: {sys_info['cpu']} | GPU: {sys_info['gpu'] if sys_info['gpu'] is not None else 'N/A'} | RAM: {sys_info['ram']} | SWAP: {sys_info['swap']}{end}")
        with open("log.txt", "a", encoding="utf-8") as f:
            f.write(f"{start} > [{level}] {datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]} - {message}\n")
            f.write(f" > [SYSTEM] {datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]} - CPU: {sys_info['cpu']} | GPU: {sys_info['gpu'] if sys_info['gpu'] is not None else 'N/A'} | RAM: {sys_info['ram']} | SWAP: {sys_info['swap']}\n{end}")
    except OSError:
        pass

def path_builder(title: str, path: str) -> str:
    slug = re.sub(r'\s+', '_', title.lower())
    os.makedirs(path, exist_ok=True)
    return os.path.join(path, f"{slug}.png")

def plot_curve(
        losses: Sequence[float],
        title: str,
        path: str,
        dataset_info: str,
        desc: bool = False,
        step: int = 10,
        scale: bool = False,
):
    y_label = "Loss"
    if scale:
        SUPERSCRIPTS = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
        if (m := math.floor(math.log10(max((abs(v) for v in losses), default=0)))) < 0:
            losses = [v * 10 ** (-m) for v in losses]
            y_label += f" (10{str(m).translate(SUPERSCRIPTS)})"

    epochs = list(range(1, len(losses) + 1))
    fig_size = (14, 5) if len(losses) > 100 else (10, 5)
    plt.figure(figsize=fig_size)
    plt.plot(epochs, losses)

    if desc:
        indices = {0, len(losses) - 1}
        indices.update(range(step, len(losses) - 1, step))
        for i in sorted(indices):
            x = epochs[i]
            y = losses[i]
            plt.scatter(x, y, color="red", s=30, zorder=3)
            plt.annotate(
                f"{y:.2f}",
                (x, y),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=8,
                color="red",
            )

    plt.xlabel("Epoch")
    plt.ylabel(y_label)
    plt.title(title)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(path_builder(f"jepa_{dataset_info}", path), bbox_inches="tight")
    plt.close()

def loss_reg(losses: list[float], title: str, path: str):
    os.makedirs(path, exist_ok=True)
    np.save(
        f"{path}/{title}_losses_{datetime.now().strftime("%Y%m%d_%H%M%S")}.npy",
        np.asarray(losses, dtype=np.float32)
    )

def get_models(seed: int) -> dict:
    return {
    "LogisticRegression": LogisticRegression(
        l1_ratio=0, max_iter=5000,
        random_state=seed, class_weight='balanced'
    ),
    "DecisionTreeClassifier": DecisionTreeClassifier(
        random_state=seed, class_weight='balanced'
    ),
    "RandomForestClassifier": RandomForestClassifier(
        criterion='entropy', n_jobs=-1,
        random_state=seed, class_weight='balanced'
    ),
    "XGBClassifier": XGBClassifier(
        n_estimators=100, learning_rate=0.1, max_depth=6,
        subsample=0.8, colsample_bytree=0.8,
        tree_method='hist', n_jobs=-1, random_state=seed,
        eval_metric='logloss'
    )
}

def save_csv_year(train_year: str, year_res: dict, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    rows = [
        {"pair": pair, "model": model, **{m: year_res[pair][model][m] for m in ["accuracy", "precision", "recall", "f1", "auc", "pr_auc"]}}
        for pair in year_res for model in
        get_models(42).keys()
    ]
    pl.DataFrame(rows).write_csv(f"{out_dir}/{train_year}.csv")

def plot_bar(
        metrics: tuple[dict[str, float], ...],
        title: str, path: str,
        datasets: tuple[str, str],
        head_types: tuple[str, ...]):
    names = list(metrics[0].keys())
    n_models = len(head_types)
    width = 0.8 / n_models
    x = np.arange(len(names))

    plt.figure(figsize=(12, 6))
    for i, head in enumerate(head_types):
        offset = (i - (n_models - 1) / 2) * width
        values = [metrics[i][k] for k in names]
        bars = plt.bar(x + offset, values, width, label=head)
        for rect, v in zip(bars, values):
            plt.text(rect.get_x() + rect.get_width() / 2, v + 1,
                     f"{v:.1f}%", ha="center", va="bottom", fontsize=9)

    plt.xticks(x, names, rotation=45, ha="right")
    plt.ylim(0.0, 108.0)
    plt.ylabel("Score")
    plt.title(title)
    plt.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02),
               ncol=n_models, frameon=False)
    plt.tight_layout()
    plt.savefig(path_builder(f"bar_{datasets[0]}_{datasets[1]}", path), bbox_inches="tight")
    plt.close()

def plot_roc_curve(
        metrics: tuple[tuple[Sequence[float], Sequence[float]], ...],
        title: str,
        path: str,
        datasets: tuple[str, str],
        head_types: tuple[str, ...],
):
    plt.figure(figsize=(7, 6))
    for i, head in enumerate(head_types):
        fpr, tpr = metrics[i]
        auc_val = float(np.trapezoid(tpr, fpr))
        plt.plot(fpr, tpr, label=f"{head} (AUC={auc_val:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlim(0.0, 1.0)
    plt.ylim(0.0, 1.02)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path_builder(f"roc_{datasets[0]}_{datasets[1]}", path), bbox_inches="tight")
    plt.close()

def plot_pr_curve(
        metrics: tuple[tuple[Sequence[float], Sequence[float]], ...],
        title: str,
        path: str,
        datasets: tuple[str, str],
        head_types: tuple[str, ...],
        ap_values: Sequence[float],
        prevalence: float,
):
    plt.figure(figsize=(7, 6))
    for i, head in enumerate(head_types):
        recall, precision = metrics[i]
        plt.plot(recall, precision, label=f"{head} (AP={ap_values[i]:.3f})")
    plt.axhline(prevalence, linestyle="--", color="gray", label=f"Baseline ({prevalence:.3f})")
    plt.xlim(0.0, 1.0)
    plt.ylim(0.0, 1.02)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(title)
    plt.legend(loc="lower left")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path_builder(f"pr_{datasets[0]}_{datasets[1]}", path), bbox_inches="tight")
    plt.close()

def plot_confusion_matrix(
        matrices: dict[str, np.ndarray],
        title: str, path: str,
        datasets: tuple[str, str],
        normalize: bool = False
):
    fig, axes = plt.subplots(2, 2, figsize=(9, 8))

    for ax, (head, matrix) in zip(axes.ravel(), matrices.items()):
        m = matrix.astype(float)
        shown = m / m.sum(axis=1, keepdims=True) if normalize else m

        im = ax.imshow(shown, cmap="Greens")
        ax.set_title(head, fontsize=10)
        ax.set_xticks([0, 1], ["Pred 0", "Pred 1"])
        ax.set_yticks([0, 1], ["True 0", "True 1"])

        for i in range(2):
            for j in range(2):
                share = m[i, j] / m[i].sum() if m[i].sum() else 0.0
                ax.text(j, i, f"{int(m[i, j]):,}\n{share:.1%}",
                        ha="center", va="center", fontsize=9,
                        color="white" if shown[i, j] > shown.max() * 0.6 else "black")

    fig.suptitle(title)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8)
    fig.savefig(path_builder(f"cm_{datasets[0]}_{datasets[1]}", path), bbox_inches="tight")
    plt.close(fig)
