"""README figures: one message per figure, one accent colour, everything else grey."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from lifelines import KaplanMeierFitter
from matplotlib.patches import FancyBboxPatch

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
ACCENT, NEUTRAL, ALERT = "#257de0", "#8c8c8c", "#d13438"
DAYS_PER_MONTH = 30.4375


def _figure(width: float, height: float, title: str, subtitle: str) -> tuple[plt.Figure, plt.Axes]:
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 12})
    fig, ax = plt.subplots(figsize=(width, height), dpi=200, facecolor="white")
    fig.text(0.03, 0.955, title, fontsize=16, fontweight="bold", color=INK, va="top")
    fig.text(0.03, 0.875, subtitle, fontsize=11.5, color=MUTED, va="top")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(length=0, colors=MUTED, labelsize=11.5)
    ax.set_axisbelow(True)
    return fig, ax


def _save(fig: plt.Figure, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def _score(models: list[dict[str, Any]], name: str, key: str) -> float:
    return next(m[key] for m in models if name in m["model_name"])


def render_transfer_figure(results_json: str | Path, fair_json: str | Path, out_png: str | Path) -> Path:
    """Study 1: test C-index per model."""
    models = json.loads(Path(results_json).read_text())["study1_rotterdam_to_gbsg2"]["models"]
    fair = json.loads(Path(fair_json).read_text())
    key = "test_stratified_cindex"
    # (label, score, saw the extra regimen_code column)
    rows = [
        ("SurvFit + Autofit", _score(models, "ECDF Rank Blend", key), False),
        ("XGBoost (AFT)", _score(fair, "survival:aft", key), False),
        ("SurvFit + TabPFN-4, no Autofit", _score(models, "label_reliability", key), True),
        ("XGBoost (Cox)", _score(fair, "survival:cox", key), False),
        ("TabPFN-4, event only", _score(models, "Naive TabPFN-4 Classifier", key), True),
        ("TabPFN-4, time only", _score(models, "Naive TabPFN-4 Regressor", key), True),
        ("Cox regression", _score(fair, "Penalized CoxPH", key), False),
    ]
    rows.sort(key=lambda r: r[1])

    fig, ax = _figure(9, 4.6, "Autofit scores highest, by a small margin", "Real patients. Average of the registry and trial test scores (C-index, higher is better).")
    fig.subplots_adjust(left=0.31, right=0.95, top=0.76, bottom=0.2)
    for y, (label, value, extra) in enumerate(rows):
        color = ACCENT if label == "SurvFit + Autofit" else NEUTRAL
        ax.scatter(value, y, s=110, facecolor="white" if extra else color, edgecolor=color, linewidth=2, zorder=3)
        ax.text(value + 0.0016, y, f"{value:.3f}", va="center", color=INK, fontweight="bold" if color == ACCENT else "normal")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    for tick, row in zip(ax.get_yticklabels(), rows):
        tick.set_color(INK)
        tick.set_fontweight("bold" if row[0] == "SurvFit + Autofit" else "normal")
    ax.set_xlim(0.648, 0.692)
    ax.set_xticks([0.65, 0.66, 0.67, 0.68, 0.69])
    ax.grid(axis="both", color=GRID, linewidth=0.8)
    fig.text(0.03, 0.04, "Hollow dots: these models also saw a column that hurts transfer (see README). The axis is zoomed in.", fontsize=10.5, color=MUTED)
    return _save(fig, out_png)


def render_shortcut_figure(results_json: str | Path, out_png: str | Path) -> Path:
    """Study 2: cross-validation score against trial score, with and without the domain notes."""
    models = json.loads(Path(results_json).read_text())["study2_cdisc_9table"]["models"]
    fig, ax = _figure(9, 4.6, "Domain notes help Autofit avoid a false clue", "Simulated patients. Both runs look equal in cross-validation, but not on the new trial.")
    fig.subplots_adjust(left=0.1, right=0.71, top=0.76, bottom=0.13)
    for name, label, color in (
        ("cdisc9_clinical_steered, ECDF", "With domain notes", ACCENT),
        ("cdisc9_unsteered, ECDF", "Without notes", NEUTRAL),
    ):
        ends = [_score(models, name, "cv_cindex"), _score(models, name, "test_trial_cindex")]
        ax.plot([0, 1], ends, color=color, linewidth=2.5, marker="o", markersize=10, markeredgecolor="white", markeredgewidth=2, clip_on=False, zorder=3)
        ax.text(1.05, ends[1], f"{ends[1]:.3f}  {label}", va="center", color=INK, fontsize=12.5, fontweight="bold" if color == ACCENT else "normal")
    ax.text(0, 0.7065, "0.70 for both", ha="center", color=INK, fontsize=12.5)
    ax.set_xlim(-0.18, 1)
    ax.set_ylim(0.63, 0.715)
    ax.set_xticks([0, 1], ["Cross-validation", "New trial"])
    for tick in ax.get_xticklabels():
        tick.set_color(INK)
        tick.set_fontsize(12.5)
    ax.set_yticks([0.64, 0.66, 0.68, 0.70])
    ax.set_ylabel("C-index", color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    return _save(fig, out_png)


def render_triage_figure(predictions_npz: str | Path, out_png: str | Path) -> Path:
    """Progression-free share over time for the three triage groups (simulated trial patients)."""
    arr = np.load(predictions_npz)
    trial = arr["test_studytype"].astype(int) == 1
    event, time = arr["test_event"][trial].astype(int), arr["test_time"][trial].astype(float) / DAYS_PER_MONTH
    risk = arr["offline_test_risk"][trial].astype(float)
    q50, q80 = np.quantile(risk, [0.5, 0.8])
    horizon = 36

    fig, ax = _figure(9, 4.6, "The alert group progresses much earlier", f"Simulated patients (n = {int(trial.sum())}). Share still without progression, by predicted risk at day 99.")
    fig.subplots_adjust(left=0.1, right=0.72, top=0.76, bottom=0.17)
    for label, mask, color, weight in (
        ("Lower risk (50%)", risk < q50, "#b0b0b0", "normal"),
        ("Medium risk (30%)", (risk >= q50) & (risk < q80), "#666666", "normal"),
        ("Alert (top 20%)", risk >= q80, ALERT, "bold"),
    ):
        km = KaplanMeierFitter().fit(time[mask], event[mask], timeline=np.linspace(0, horizon, 721))
        curve = km.survival_function_.iloc[:, 0]
        band = km.confidence_interval_
        shown = curve.index >= 99 / DAYS_PER_MONTH
        ax.fill_between(curve.index[shown], band.iloc[:, 0][shown], band.iloc[:, 1][shown], step="post", color=color, alpha=0.1, linewidth=0)
        ax.step(curve.index[shown], curve[shown], where="post", color=color, linewidth=2.5)
        ax.text(horizon + 0.8, curve.iloc[-1], label, va="center", color=INK, fontsize=12.5, fontweight=weight)
    ax.set_xlim(0, horizon)
    ax.set_ylim(0, 1.02)
    ax.set_xticks(range(0, horizon + 1, 6))
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Months since treatment start", color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    return _save(fig, out_png)


def render_workflow_figure(out_png: str | Path) -> Path:
    """The five steps from patient data to alerts."""
    steps = [
        ("Patient data", "event + time"),
        ("SurvFit", "one fair risk target"),
        ("Autofit + TabPFN-4", "finds good features"),
        ("Offline export", "no cloud needed"),
        ("Triage service", "raises alerts"),
    ]
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"]})
    fig, ax = plt.subplots(figsize=(11, 1.5), dpi=200, facecolor="white")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    for i, (name, note) in enumerate(steps):
        x, own = i * 2.2, name == "SurvFit"
        ax.add_patch(
            FancyBboxPatch((x, 0), 1.8, 1, boxstyle="round,pad=0,rounding_size=0.12", facecolor=ACCENT if own else "#f3f4f6", edgecolor="none")
        )
        ax.text(x + 0.9, 0.62, name, ha="center", va="center", fontsize=12, fontweight="bold", color="white" if own else INK)
        ax.text(x + 0.9, 0.32, note, ha="center", va="center", fontsize=10.5, color="white" if own else MUTED)
        if i:
            ax.annotate("", (x - 0.05, 0.5), (x - 0.35, 0.5), arrowprops={"arrowstyle": "->", "color": MUTED, "linewidth": 1.8})
    ax.set_xlim(-0.05, 10.65)
    ax.set_ylim(-0.15, 1.15)
    ax.axis("off")
    return _save(fig, out_png)
