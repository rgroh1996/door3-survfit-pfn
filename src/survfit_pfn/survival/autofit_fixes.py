"""Upstream bugfixes and rank-space ensembling extensions for PriorLabs/autofit.

Documents, reproduces, and patches three concrete weaknesses on `PriorLabs/autofit` (`v0.1.3` / `main`):

1. **Leading-zero string-code corruption & multi-column target crash in `autofit.session.scoring` (`predict_csv`, `_lookup_tables`, `score_csv`):**
   `data.canonical_frame()` carefully pins fit-time `object` columns to `str` (`str_cols`) so digit-like
   string codes (e.g. clinical site/MedDRA/ATC codes `"001"`, `"042"`) are not cast to integers when a
   new prediction batch happens to contain only numeric-looking codes. However, `scoring.predict_csv`
   (line 80), `scoring._lookup_tables` (line 177), and `scoring.score_csv` (line 227) call bare
   `pd.read_csv(path)` *before* `model.predict()` invokes `canonical_frame()`. At that point `"001"` has
   already been parsed as `int64` `1`, which `canonical_frame()` then stringifies to `"1"`, silently
   breaking category matching across both primary and relational lookup tables. Additionally, `score_csv`
   crashes with `TypeError: unhashable type: 'list'` on multi-column `Autofit.fit` targets.

2. **Scale-dominated linear averaging on rank/concordance metrics in `autofit.core.ensemble`:**
   `greedy_ensemble()` averages raw OOF predictions linearly (`(base + oof) / (k + 1)`). On rank metrics
   (`roc_auc`, `average_precision`, Harrell's C-index), experiments that alter prediction spread (e.g.
   `REGRESSION_Y_PREPROCESS_TRANSFORMS=["safepower"]`, `output_type="median"`, or different survival
   surrogate targets) have incompatible variances, causing high-variance members to dominate linear sums.
   Rank-percentile averaging (`(rank - 0.5) / N` via empirical CDF) makes blends scale-invariant and
   preserves each experiment's ordering signal at both OOF selection and test-time inference.

3. **`UsageLimitReached` swallowed in `autofit.core.evaluate.evaluate` (L1585 vs L1714):**
   `evaluate()` explicitly re-raises `UsageLimitReached` out of the `server_cv` try-block (`L1585:
   except UsageLimitReached: raise  # every fold on its own would be refused too`), intending to end the
   experiment. However, the outer `except Exception as e:` block at `L1714` catches `UsageLimitReached`,
   swallows it into a normal `status="error"` return without marking `_budget.json`, and exits `0`—causing
   the autonomous agent to keep authoring and running every remaining experiment slot against a depleted
   API token quota.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import importlib

autofit_evaluate = importlib.import_module("autofit.core.evaluate")
from autofit.core.autofit import _object_columns
from autofit.core.data import _READ_CSV_KWARGS, canonical_target
from autofit.core.ensemble import _greedy_select
from autofit.core.evaluate import BudgetExhausted, _call_metric, class_labels
from autofit.core.models import UsageLimitReached
from autofit.records import experiment_dir_name, greater_is_better, read_budget
from autofit.session import scoring as autofit_scoring
from autofit.session.sessions import MAIN_TABLE


def read_csv_preserving_fit_strings(
    path: str | Path,
    ref_frame: pd.DataFrame,
    extra_str_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Read a CSV pinning every column that was `object` at fit time to `str`."""
    str_cols = set(_object_columns(dict(ref_frame.dtypes)))
    if extra_str_cols:
        str_cols.update(extra_str_cols)
    # Intersect with header columns so extra_str_cols or dropped columns never error
    header = pd.read_csv(path, nrows=0, **_READ_CSV_KWARGS).columns
    present_str = [str(c) for c in header if str(c) in str_cols]
    dtype = dict.fromkeys(present_str, str) or None
    return pd.read_csv(path, dtype=dtype, **_READ_CSV_KWARGS)


def fixed_lookup_tables(
    tables: dict[str, str] | None, training: dict[str, pd.DataFrame]
) -> dict[str, pd.DataFrame]:
    """Fixed replacement for `autofit.session.scoring._lookup_tables` preserving leading-zero codes."""
    if not tables:
        return {}
    if set(tables) != set(training):
        trained = ", ".join(sorted(training)) or "none"
        raise ValueError(
            f"the session's lookup tables are {trained}: give all of them, or none "
            f"to keep the ones it was fit with (got {', '.join(sorted(tables))})"
        )
    out = {}
    for name, path in tables.items():
        ref = training[name]
        df = read_csv_preserving_fit_strings(path, ref)
        missing = [c for c in ref.columns if c not in df.columns]
        if missing:
            raise ValueError(f"table {name!r} lacks training columns: {missing}")
        out[name] = df[list(ref.columns)]
    return out


def fixed_predict_csv(
    session_dir: str | Path,
    data: str | Path,
    output: str | Path | None = None,
    *,
    tables: dict[str, str] | None = None,
    experiment: str | None = None,
) -> dict:
    """Fixed replacement for `autofit.session.scoring.predict_csv` preserving leading-zero codes."""
    model = autofit_scoring.load_model(session_dir)
    training = autofit_scoring._training(session_dir)
    X_train, _, training_tables = training
    new_tables = fixed_lookup_tables(tables, training_tables)
    df = read_csv_preserving_fit_strings(data, X_train)
    X, dropped = autofit_scoring._features(session_dir, df, X_train)
    used = None
    if experiment is not None:
        key = experiment_dir_name(model.session_dir_, experiment, succeeded=True)
        model, used = autofit_scoring.experiment_model(model, key, training)
    features = {MAIN_TABLE: X, **new_tables} if new_tables else X
    out = pd.DataFrame(index=X.index)
    if model.task == "regression":
        out["prediction"] = model.predict(features)
    else:
        out["prediction"], proba = model._outputs(features)
        for i, label in enumerate(model.classes_):
            out[f"proba_{label}"] = proba[:, i]
    out = pd.concat([df[[c for c in dropped if c not in out.columns]], out], axis=1)
    key = used["experiment"] if used else None
    path = Path(output) if output else autofit_scoring.default_output(data, key)
    out.to_csv(path, index=False)
    return {
        "rows": len(out),
        "predictions": str(path.resolve()),
        **({"experiment": used} if used else {}),
        "dropped_columns": dropped,
        "coerced_to_missing": autofit_scoring._coerced(X, X_train),
    }


def fixed_score_csv(
    session_dir: str | Path,
    test: str | Path,
    *,
    tables: dict[str, str] | None = None,
    experiments: list[str] | None = None,
) -> dict:
    """Fixed replacement for `autofit.session.scoring.score_csv` supporting multi-col targets & string codes."""
    model = autofit_scoring.load_model(session_dir)
    meta = autofit_scoring._meta(session_dir)
    raw_target = (meta.get("data") or {}).get("target") or getattr(
        model, "train_target_", None
    )
    target_cols = (
        list(raw_target)
        if isinstance(raw_target, (list, tuple))
        else ([raw_target] if raw_target else [])
    )
    training = autofit_scoring._training(session_dir)
    X_train, y_train, training_tables = training
    df = read_csv_preserving_fit_strings(test, X_train, extra_str_cols=target_cols)
    missing_targets = [t for t in target_cols if t not in df.columns]
    if not target_cols or missing_targets:
        raise ValueError(f"the test set needs target column(s) {target_cols!r}")
    labeled = df[target_cols].notna().all(axis=1)
    if not labeled.any():
        raise ValueError(
            f"the test set has no complete values in target column(s) {target_cols!r}"
        )
    df_lab = df[labeled].reset_index(drop=True)
    y_slice = (
        df_lab[target_cols[0]] if len(target_cols) == 1 else df_lab[target_cols]
    )
    y = canonical_target(y_slice)
    if len(target_cols) == 1:
        autofit_scoring._check_labels(model, y)
    new_tables = fixed_lookup_tables(tables, training_tables)
    X, dropped = autofit_scoring._features(
        session_dir, df_lab.drop(columns=target_cols), X_train
    )
    features = {MAIN_TABLE: X, **new_tables} if new_tables else X
    session = Path(model.session_dir_)
    keys = dict.fromkeys(
        experiment_dir_name(session, ref, succeeded=True) for ref in experiments or []
    )
    baseline_key = experiment_dir_name(session, "baseline", succeeded=True)
    metric, custom_metric_path = autofit_scoring.session_metric(session)
    fn, _ = autofit_scoring._resolve_metric(metric, custom_metric_path, X=X)
    baseline, baseline_info = autofit_scoring.experiment_model(
        model, baseline_key, training
    )
    tabpfn = autofit_scoring._score(baseline, fn, X, y, y_train)
    picked = []
    for key in keys:
        if key == baseline_key:
            picked.append({**baseline_info, "score": tabpfn})
        else:
            single, info = autofit_scoring.experiment_model(model, key, training)
            picked.append(
                {**info, "score": autofit_scoring._score(single, fn, features, y, y_train)}
            )
    return {
        "metric": metric,
        "greater_is_better": greater_is_better(read_budget(session), metric),
        "rows": len(df_lab),
        "unlabeled_rows": int((~labeled).sum()),
        "final_model": getattr(model, "final_experiments_", None),
        "autofit": autofit_scoring._score(model, fn, features, y, y_train),
        "tabpfn": tabpfn,
        **({"experiments": picked} if experiments else {}),
        "dropped_columns": dropped,
        "coerced_to_missing": autofit_scoring._coerced(X, X_train),
    }


def fixed_check_budget(experiments_dir: str, log_path: str) -> None:
    """Fixed `_check_budget` halting immediately when `_budget.json` records `usage_limit_reached`."""
    budget_path = Path(experiments_dir) / "_budget.json"
    if budget_path.exists():
        budget = json.loads(budget_path.read_text())
        if budget.get("usage_limit_reached"):
            raise BudgetExhausted(
                f"TabPFN API token limit reached ({budget['usage_limit_reached']}). "
                "Do NOT run more experiments. Summarize your findings and stop."
            )
        max_iterations = budget.get("max_iterations")
        log_file = Path(log_path)
        if log_file.exists():
            records = []
            for line in log_file.read_text().strip().splitlines():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
            if max_iterations and len(records) >= max_iterations:
                raise BudgetExhausted(
                    f"Experiment budget reached ({len(records)}/{max_iterations}). "
                    "Do NOT run more experiments. Summarize your findings and stop."
                )


_STOCK_EVALUATE = autofit_evaluate.evaluate


def fixed_evaluate_with_quota_halt(*args: object, **kwargs: object) -> dict:
    """Fixed wrapper around `autofit.core.evaluate.evaluate` that propagates `UsageLimitReached`.

    Stock `evaluate()` catches `UsageLimitReached` inside its outer `except Exception:` block
    (line 1714), returning `status='error'` without halting `_budget.json` or raising. This wrapper
    enforces `fixed_check_budget` upfront, detects swallowed `UsageLimitReached` records, persists
    `usage_limit_reached` into `_budget.json`, prints the terminal halt banner, and raises
    `UsageLimitReached` so neither `Autofit.fit()` nor the agent wastes remaining iterations.
    """
    main_file = getattr(sys.modules.get("__main__"), "__file__", None)
    exp_dir = kwargs.get("experiment_dir")
    exps_dir = kwargs.get("experiments_dir")
    log_path = kwargs.get("log_path")
    exp_name = str(kwargs.get("experiment_name", "experiment"))
    _, resolved_exps_dir, resolved_log = autofit_evaluate._resolve_output_paths(
        str(exp_dir) if exp_dir is not None else None,
        str(exps_dir) if exps_dir is not None else None,
        str(log_path) if log_path is not None else None,
        exp_name,
        main_file,
    )
    fixed_check_budget(resolved_exps_dir, resolved_log)

    record = _STOCK_EVALUATE(*args, **kwargs)
    err_text = str((record.get("metrics") or {}).get("error") or "")
    if record.get("status") == "error" and err_text.startswith("UsageLimitReached:"):
        reason = err_text.removeprefix("UsageLimitReached:").strip()
        budget_path = Path(resolved_exps_dir) / "_budget.json"
        if budget_path.exists():
            budget = json.loads(budget_path.read_text())
            budget["usage_limit_reached"] = reason
            budget_path.write_text(json.dumps(budget, indent=2))
        print(
            f"[autofit] TabPFN API token limit reached ({reason}). "
            "Do NOT run more experiments. Summarize your findings and stop.",
            flush=True,
        )
        raise UsageLimitReached(reason)
    return record


def apply_autofit_runtime_patches() -> None:
    """Apply drop-in leading-zero, multi-column target, and quota-halt patches to `autofit`."""
    autofit_scoring._lookup_tables = fixed_lookup_tables
    autofit_scoring.predict_csv = fixed_predict_csv
    autofit_scoring.score_csv = fixed_score_csv
    autofit_evaluate._check_budget = fixed_check_budget
    autofit_evaluate.evaluate = fixed_evaluate_with_quota_halt


# ---------------------------------------------------------------------------
# Rank-Space Greedy Ensembling + Empirical-CDF Calibrated Test Inference
# ---------------------------------------------------------------------------


def to_empirical_percentiles(arr: np.ndarray) -> np.ndarray:
    """Convert 1D or (R, N) prediction array into uniform (0, 1) rank percentiles."""
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 1:
        n = len(arr)
        return (rankdata(arr, method="average") - 0.5) / max(n, 1)
    if arr.ndim == 2:
        out = np.empty_like(arr, dtype=np.float64)
        n = arr.shape[1]
        for r in range(arr.shape[0]):
            out[r] = (rankdata(arr[r], method="average") - 0.5) / max(n, 1)
        return out
    # (R, N, C) classification probabilities: rank positive class column 1 for binary
    if arr.ndim == 3 and arr.shape[2] == 2:
        out = arr.copy()
        n = arr.shape[1]
        for r in range(arr.shape[0]):
            p1 = (rankdata(arr[r, :, 1], method="average") - 0.5) / max(n, 1)
            out[r, :, 1] = p1
            out[r, :, 0] = 1.0 - p1
        return out
    return arr


class EmpiricalCDFRankBlender:
    """Scale-invariant rank blender that works identically on 1 row or 10,000 test rows.

    Fits each member's empirical cumulative distribution function (ECDF) on its OOF
    predictions during training, then maps any single new patient's raw prediction
    `x` to `F_member(x) in (0, 1)` via linear interpolation on sorted OOF quantiles.
    Unlike batch `rankdata(X_test)`, ECDF rank blending is 100% row-independent!
    """

    def __init__(self, weights: dict[str, float], oof_references: dict[str, np.ndarray]):
        total = float(sum(weights.values()))
        self.weights = {k: float(w) / total for k, w in weights.items() if w > 0}
        self.sorted_refs: dict[str, np.ndarray] = {}
        for name in self.weights:
            ref = np.asarray(oof_references[name], dtype=np.float64).reshape(-1)
            ref = ref[np.isfinite(ref)]
            self.sorted_refs[name] = np.sort(ref) if len(ref) else np.array([0.0])

    def map_single_member(self, name: str, raw_preds: np.ndarray) -> np.ndarray:
        ref = self.sorted_refs[name]
        n = len(ref)
        x = np.asarray(raw_preds, dtype=np.float64).reshape(-1)
        left = np.searchsorted(ref, x, side="left")
        right = np.searchsorted(ref, x, side="right")
        mid_rank = 0.5 * (left + right)
        return np.clip((mid_rank + 0.5) / (n + 1.0), 1e-6, 1.0 - 1e-6)

    def blend(self, member_predictions: dict[str, np.ndarray]) -> np.ndarray:
        first = next(iter(self.weights))
        acc = np.zeros(len(member_predictions[first]), dtype=np.float64)
        for name, weight in self.weights.items():
            acc += weight * self.map_single_member(name, member_predictions[name])
        return acc


def rank_greedy_ensemble(
    metric_fn: Callable,
    y_true: pd.Series | pd.DataFrame | np.ndarray,
    experiments_dir: str | Path,
    *,
    task: str = "regression",
    lower_is_better: bool = False,
    max_size: int = 50,
    y_train: pd.Series | pd.DataFrame | np.ndarray | None = None,
) -> tuple[dict, EmpiricalCDFRankBlender] | tuple[None, None]:
    """Run greedy forward selection over rank-normalized OOF predictions and fit ECDF blender."""
    exp_dir = Path(experiments_dir)
    if not exp_dir.exists():
        return None, None

    expected_len = len(y_true)
    is_regression = task == "regression"
    oof_filename = "oof_preds.npy" if is_regression else "oof_probas.npy"

    raw_candidates: dict[str, np.ndarray] = {}
    rank_candidates: dict[str, np.ndarray] = {}

    for run_dir in sorted(exp_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        oof_path = run_dir / oof_filename
        result_path = run_dir / "result.json"
        if not oof_path.exists() or not result_path.exists():
            continue
        result = json.loads(result_path.read_text())
        if result.get("status") != "success":
            continue
        stack = np.load(oof_path)
        if stack.shape[1] != expected_len:
            continue
        raw_candidates[run_dir.name] = stack
        rank_candidates[run_dir.name] = to_empirical_percentiles(stack)

    if len(rank_candidates) < 2:
        return None, None

    if not is_regression:
        classes = class_labels(y_true if y_train is None else y_train)

    def _score(avg_stack: np.ndarray) -> float:
        scores = []
        for oof_r in avg_stack:
            if is_regression:
                scores.append(_call_metric(metric_fn, y_true, oof_r, None, y_train=y_train))
            else:
                pred_labels = classes[np.argmax(oof_r, axis=1)]
                scores.append(
                    _call_metric(metric_fn, y_true, pred_labels, oof_r, y_train=y_train)
                )
        return float(np.mean(scores))

    selected = _greedy_select(
        rank_candidates,
        _score,
        lower_is_better=lower_is_better,
        max_size=max_size,
    )
    if not selected:
        return None, None

    counts: dict[str, int] = {}
    for name in selected:
        counts[name] = counts.get(name, 0) + 1
    total = len(selected)
    weights = {name: c / total for name, c in counts.items()}

    blended_oof = sum(rank_candidates[name] * w for name, w in weights.items())
    rank_score = _score(blended_oof)

    # Also compute linear blend score on the same candidate pool for direct A/B comparison
    linear_selected = _greedy_select(
        raw_candidates,
        _score,
        lower_is_better=lower_is_better,
        max_size=max_size,
    )
    lin_counts: dict[str, int] = {}
    for name in linear_selected:
        lin_counts[name] = lin_counts.get(name, 0) + 1
    lin_weights = {name: c / len(linear_selected) for name, c in lin_counts.items()}
    lin_oof = sum(raw_candidates[name] * w for name, w in lin_weights.items())
    linear_score = _score(lin_oof)

    blender = EmpiricalCDFRankBlender(weights=weights, oof_references=raw_candidates)
    summary = {
        "score_rank_ensemble": rank_score,
        "score_linear_ensemble": linear_score,
        "rank_gain_over_linear": (
            (linear_score - rank_score) if lower_is_better else (rank_score - linear_score)
        ),
        "weights_rank": weights,
        "weights_linear": lin_weights,
        "n_candidates": len(rank_candidates),
        "oof_rank_blend": blended_oof,
    }
    return summary, blender
