"""Γραφήματα σύγκρισης μοντέλων."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ai4i.plots import savefig
from .compare import MODEL_ORDER

# Σταθερό χρώμα ανά μοντέλο
COLORS = {"Baseline": "#bdbdbd", "Δέντρο (gini)": "#257de0", "Δέντρο (entropy)": "#f47230",
          "Random Forest": "#00b894", "Gradient Boosting": "#6a4ce2", "Logistic Regression": "#8a8a8a",
          "kNN": "#5a5a5a"}


def plot_comparison(summary: pd.DataFrame, out: Path, name: str = "S01_model_comparison"):
    """Ένα πάνελ ανά (dataset, task): μέσο F1 ± std για κάθε μοντέλο."""
    groups = list(summary.groupby(["dataset", "task"], sort=False))
    n = len(groups)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 3.4 * rows), squeeze=False)
    for ax, ((ds, task), g) in zip(axes.flat, groups):
        g = g.set_index("model").reindex([m for m in MODEL_ORDER if m in set(g.model.astype(str))])
        y = np.arange(len(g))[::-1]
        for yi, (m, r) in zip(y, g.iterrows()):
            ax.errorbar(r.f1_mean, yi, xerr=r.f1_std, fmt="o", ms=7, color=COLORS[m], ecolor=COLORS[m],
                        elinewidth=1.5, capsize=3)
            right = r.f1_mean + r.f1_std + 0.02
            if right > 0.95:   # κοντά στο 1: η τιμή μπαίνει αριστερά του σημείου
                ax.text(r.f1_mean - r.f1_std - 0.02, yi, f"{r.f1_mean:.2f}", va="center", ha="right", fontsize=7.5)
            else:
                ax.text(right, yi, f"{r.f1_mean:.2f}", va="center", fontsize=7.5)
        ax.set_yticks(y, g.index, fontsize=8)
        ax.set_xlim(0, 1.05)
        ax.set_title(f"{ds}: {task}", fontsize=9.5)
        ax.grid(axis="y", visible=False)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("F1 (μέσος όρος ± std, επαναλαμβανόμενη CV)")
    fig.tight_layout()
    savefig(fig, out, name)


def plot_accuracy_vs_interpretability(summary: pd.DataFrame, out: Path, name: str = "S02_tree_vs_rf"):
    """Διαφορά Random Forest - καλύτερο δέντρο ανά εργασία: πόσο «κοστίζει» η ερμηνευσιμότητα."""
    rows = []
    for (ds, task), g in summary.groupby(["dataset", "task"], sort=False):
        g = g.set_index(g.model.astype(str))
        tree = max(g.loc["Δέντρο (gini)", "f1_mean"], g.loc["Δέντρο (entropy)", "f1_mean"])
        rows.append((f"{ds}: {task}", g.loc["Random Forest", "f1_mean"] - tree))
    labels, diffs = zip(*rows)
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(rows) + 1.2))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, diffs, color=["#00b894" if d > 0 else "#257de0" for d in diffs], height=0.55)
    for yi, d in zip(y, diffs):
        ax.text(d + (0.003 if d >= 0 else -0.003), yi, f"{d:+.3f}", va="center", ha="left" if d >= 0 else "right", fontsize=8)
    ax.axvline(0, color="#191919", lw=0.8)
    ax.set_yticks(y, labels, fontsize=8)
    ax.set_xlabel("F1(Random Forest) − F1(καλύτερο δέντρο)")
    ax.set_title("Κόστος ερμηνευσιμότητας: πόσο καλύτερο είναι το «μαύρο κουτί»;", fontsize=10)
    ax.grid(axis="y", visible=False)
    lim = max(abs(min(diffs)), abs(max(diffs))) * 1.4 + 0.01
    ax.set_xlim(-lim, lim)
    savefig(fig, out, name)
