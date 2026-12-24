"""Score the Study 1 classical baselines without `regimen_code` (offline, no API key)."""

from __future__ import annotations

import json
from pathlib import Path

from survfit_pfn.data import load_rotterdam_gbsg2_benchmark
from survfit_pfn.survival import OutOfFoldSurvivalEncoder, make_stratified_survival_folds
from survfit_pfn.survival.harness import evaluate_classical_survival_baselines

OUT = Path(__file__).resolve().parents[1] / "outputs" / "study1_fair_baselines.json"


def main() -> None:
    bundle = load_rotterdam_gbsg2_benchmark()
    bundle.train_main = bundle.train_main.drop(columns="regimen_code")
    bundle.test_main = bundle.test_main.drop(columns="regimen_code")
    folds = make_stratified_survival_folds(bundle.train_event, bundle.train_time, n_splits=5, random_state=42)
    target = OutOfFoldSurvivalEncoder(method="deviance").fit_transform_oof(bundle.train_event, bundle.train_time, folds)
    keys = ("cv_cindex", "test_stratified_cindex", "test_trial_cindex", "test_registry_cindex", "test_uno_ipcw_cindex")
    rows = [
        {"model_name": m.model_name, **{k: round(float(getattr(m, k)), 5) for k in keys}}
        for m in evaluate_classical_survival_baselines(bundle, folds, target)
    ]
    OUT.write_text(json.dumps(rows, indent=2) + "\n")
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
