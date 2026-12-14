"""Figures saved to outputs/figures (Matplotlib + Seaborn only).

Figures only show tag labels, never Amharic words, because Matplotlib's
default font has no Ethiopic glyphs.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

sns.set_theme(style="whitegrid", context="notebook")
ACCENT = "#2f6f5e"


def _save(fig, path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def tag_distribution(inventory: pd.DataFrame, path: Path) -> None:
    df = inventory[inventory["count"] > 0].sort_values("count", ascending=False)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.bar(df["tag"], df["count"], color=ACCENT)
    ax.set_yscale("log")
    ax.set_ylabel("tokens (log scale)")
    ax.set_title("WIC tag frequencies")
    ax.tick_params(axis="x", rotation=60)
    _save(fig, path)


def heatmap(matrix: pd.DataFrame, path: Path, title: str, xlabel: str, ylabel: str,
            cmap: str = "mako_r", vmax: float = None) -> None:
    n = max(len(matrix.index), len(matrix.columns))
    size = max(7.0, 0.36 * n + 3)
    fig, ax = plt.subplots(figsize=(size, size * 0.85))
    sns.heatmap(matrix, ax=ax, cmap=cmap, vmin=0, vmax=vmax, square=True,
                linewidths=0.3, linecolor="white", cbar_kws={"shrink": 0.7})
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=90)
    ax.tick_params(axis="y", rotation=0)
    _save(fig, path)


def initial_probabilities(pi: pd.Series, path: Path) -> None:
    s = pi.sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.bar(s.index, s.values, color=ACCENT)
    ax.set_ylabel("π(t)")
    ax.set_title("Initial tag probabilities")
    ax.tick_params(axis="x", rotation=60)
    _save(fig, path)


def tuning(df: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.5))
    group_cols = ["unk_mode", "unk_threshold"] if "unk_mode" in df.columns else ["unk_threshold"]
    for key, g in df.groupby(group_cols):
        key = key if isinstance(key, tuple) else (key,)
        names = {"unk_threshold": "k", "unk_mode": "class"}
        label = ", ".join(f"{names[c]}={v}" for c, v in zip(group_cols, key))
        g = g.sort_values("alpha")
        ax.plot(g["alpha"], g["val_accuracy"], marker="o", label=label)
    ax.set_xscale("log")
    ax.set_xlabel("α (log scale)")
    ax.set_ylabel("validation accuracy")
    ax.set_title("HMM settings on the validation set")
    ax.legend(fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.21))
    _save(fig, path)


def per_tag_f1(per_tag: pd.DataFrame, path: Path) -> None:
    df = per_tag[per_tag["support"] > 0].sort_values("support", ascending=False)
    long = df.melt(id_vars="tag", value_vars=["f1_hmm", "f1_baseline"], var_name="system", value_name="F1")
    long["system"] = long["system"].map({"f1_hmm": "HMM", "f1_baseline": "Most-frequent-tag baseline"})
    fig, ax = plt.subplots(figsize=(12, 4.5))
    sns.barplot(data=long, x="tag", y="F1", hue="system", ax=ax, palette=[ACCENT, "#c9a227"])
    ax.set_title("F1 per tag on the WIC test set (tags ordered by frequency)")
    ax.tick_params(axis="x", rotation=60)
    ax.set_ylim(0, 1)
    _save(fig, path)
