"""Render the README figures from the saved results."""

from __future__ import annotations

from pathlib import Path

from survfit_pfn.viz import (
    render_shortcut_figure,
    render_transfer_figure,
    render_triage_figure,
    render_workflow_figure,
)

OUT = Path(__file__).resolve().parents[1] / "outputs"


def main() -> None:
    results = OUT / "benchmark_results.json"
    print(render_workflow_figure(OUT / "workflow.png"))
    print(render_transfer_figure(results, OUT / "study1_fair_baselines.json", OUT / "study1_transfer.png"))
    print(render_shortcut_figure(results, OUT / "study2_shortcut.png"))
    print(render_triage_figure(OUT / "cdisc9_predictions.npz", OUT / "triage_groups.png"))


if __name__ == "__main__":
    main()
