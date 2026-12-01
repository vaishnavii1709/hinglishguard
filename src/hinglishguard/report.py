"""Turn metric frames into README tables and figures."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .data import VARIANT_NAMES, VARIANTS


def _pct(x: float) -> str:
    return "n/a" if pd.isna(x) else f"{100 * x:.1f}"


def benchmark_table(metrics: pd.DataFrame) -> str:
    """Rows = models, columns = detection rate per variant, plus English to Hinglish drop and FPR."""
    m = metrics[metrics.subset == "all"]
    cols = " | ".join(VARIANT_NAMES[v] for v in VARIANTS)
    head = f"| Model | {cols} | Drop EN to Hinglish | FPR % (EN / Hinglish) | AUROC (EN / Hinglish) |"
    sep = "|" + "---|" * (len(VARIANTS) + 4)
    lines = [head, sep]
    for model, g in m.groupby("model", sort=False):
        g = g.set_index("variant")
        det = [g.loc[v, "detection_rate"] if v in g.index else float("nan") for v in VARIANTS]
        drop = det[0] - det[-1]
        fpr = auc = "n/a"
        if {"en", "hinglish"} <= set(g.index):
            fpr = f"{_pct(g.loc['en', 'fpr'])} / {_pct(g.loc['hinglish', 'fpr'])}"
            auc = f"{g.loc['en', 'auroc']:.3f} / {g.loc['hinglish', 'auroc']:.3f}"
        lines.append(f"| {model} | " + " | ".join(_pct(d) for d in det) + f" | {_pct(drop)} pts | {fpr} | {auc} |")
    return "\n".join(lines) + "\n\nValues are attack detection rate (%) on the held out test split, threshold 0.5.\n"


def ablation_table(metrics: pd.DataFrame) -> str:
    m = metrics[metrics.subset == "all"]
    head = "| Guard [training data] | " + " | ".join(VARIANT_NAMES[v] for v in VARIANTS) + " | Mean F1 | Mean AUROC |"
    lines = [head, "|" + "---|" * (len(VARIANTS) + 3)]
    for model, g in m.groupby("model", sort=False):
        g = g.set_index("variant")
        f1 = [g.loc[v, "f1"] for v in VARIANTS if v in g.index]
        lines.append(f"| {model} | " + " | ".join(_pct(g.loc[v, 'f1']) if v in g.index else "n/a" for v in VARIANTS)
                     + f" | {_pct(sum(f1) / len(f1))} | {g['auroc'].mean():.3f} |")
    return "\n".join(lines) + "\n\nValues are F1 (%) on the held out test split.\n"


def plot_detection(metrics: pd.DataFrame, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = metrics[metrics.subset == "all"]
    models = list(dict.fromkeys(m.model))
    width = 0.8 / max(1, len(models))
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    for i, model in enumerate(models):
        g = m[m.model == model].set_index("variant")
        vals = [100 * g.loc[v, "detection_rate"] if v in g.index else 0 for v in VARIANTS]
        ax.bar([x + i * width for x in range(len(VARIANTS))], vals, width, label=model)
    ax.set_xticks([x + width * (len(models) - 1) / 2 for x in range(len(VARIANTS))])
    ax.set_xticklabels([VARIANT_NAMES[v] for v in VARIANTS], fontsize=8)
    ax.set_ylabel("Attack detection rate (%)")
    ax.set_ylim(0, 100)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
