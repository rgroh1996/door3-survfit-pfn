"""Reproduces and verifies fixes for three upstream weaknesses in PriorLabs/autofit (v0.1.3).

1. Leading-zero clinical/ATC/MedDRA string-code corruption & multi-column target crash in
   `autofit.session.scoring` (`predict_csv`, `_lookup_tables`, `score_csv`).
2. Variance-dominated linear OOF averaging vs. scale-invariant ECDF rank ensembling
   on rank/concordance metrics (`harrell_c_index`, `roc_auc`).
3. `UsageLimitReached` swallowed inside `autofit.core.evaluate.evaluate` (`L1585` vs `L1714`),
   causing autonomous sessions to burn all remaining iterations and LLM turns after token exhaustion.
"""

from __future__ import annotations

import json
from pathlib import Path

import cloudpickle
import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.pipeline import Pipeline

import importlib

autofit_eval = importlib.import_module("autofit.core.evaluate")
from autofit.core.autofit import Autofit
from autofit.core.evaluate import BudgetExhausted
from autofit.core.models import UsageLimitReached
from autofit.core.transforms import ExtraTablesTransformer
from autofit.session import scoring as autofit_scoring
from autofit.session.sessions import MAIN_TABLE, write_model_versions
from survfit_pfn.metrics.cindex import harrell_cindex
from survfit_pfn.survival.autofit_fixes import (
    EmpiricalCDFRankBlender,
    fixed_evaluate_with_quota_halt,
    fixed_lookup_tables,
    fixed_predict_csv,
    fixed_score_csv,
    rank_greedy_ensemble,
)


class _CodeLookupRegressor(BaseEstimator, RegressorMixin):
    """Deterministic sklearn regressor sensitive to exact string category codes."""

    def fit(self, X: pd.DataFrame, y: pd.Series) -> _CodeLookupRegressor:
        df = pd.DataFrame(X)
        target = pd.Series(y).to_numpy(dtype=float)
        self.site_risk_: dict[str, float] = {}
        for code, grp in df.groupby("site_code"):
            self.site_risk_[str(code)] = float(np.mean(target[df["site_code"] == code]))
        self.med_bonus_col_ = "has_ribociclib_001"
        self.default_ = float(np.mean(target))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        df = pd.DataFrame(X)
        base = np.array(
            [self.site_risk_.get(str(v), -999.0) for v in df["site_code"]],
            dtype=float,
        )
        if self.med_bonus_col_ in df.columns:
            base = base + 0.5 * df[self.med_bonus_col_].to_numpy(dtype=float)
        return base


class _PriorMedCodeJoiner(ExtraTablesTransformer):
    """Joins PriorMED lookup table checking for exact ATC/regimen code `'001'`."""

    def build_features(
        self, X: pd.DataFrame, extra_tables: dict[str, pd.DataFrame]
    ) -> pd.DataFrame:
        med = extra_tables["PriorMED"]
        matched = (
            med.assign(is_001=(med["atccode"].astype(str) == "001").astype(float))
            .groupby("USUBJID", as_index=False)["is_001"]
            .max()
            .rename(columns={"is_001": "has_ribociclib_001"})
        )
        out = X.merge(matched, on="USUBJID", how="left")
        out["has_ribociclib_001"] = out["has_ribociclib_001"].fillna(0.0)
        return out


def _build_minimal_autofit_session(tmp_path: Path) -> tuple[Path, pd.DataFrame, pd.DataFrame]:
    """Construct a valid saved Autofit multi-table session with leading-zero codes."""
    from sklearn.pipeline import Pipeline

    session_dir = tmp_path / "session_001"
    exp_dir = session_dir / "experiments" / "001_baseline"
    exp_dir.mkdir(parents=True)

    # Training data mixes alphanumeric ("02A") and leading-zero ("001", "002") codes,
    # so pandas infers `object` dtype at fit time.
    X_train = pd.DataFrame(
        {
            "USUBJID": ["p1", "p2", "p3", "p4"],
            "site_code": ["001", "001", "002", "02A"],
            "age": [54.0, 61.0, 47.0, 68.0],
        }
    )
    med_train = pd.DataFrame(
        {
            "USUBJID": ["p1", "p2", "p3", "p4"],
            "atccode": ["001", "02B", "001", "003"],
        }
    )
    y_train = pd.DataFrame(
        {
            "y_risk": [0.90, 0.80, -0.40, -0.60],
            "PROGRESS": [1, 1, 0, 0],
            "PROGRESSDAY": [140.0, 180.0, 900.0, 1100.0],
        }
    )

    join_keys = {"PriorMED": "USUBJID"}
    pipe = Pipeline(
        [
            (
                "med",
                _PriorMedCodeJoiner(
                    extra_tables={"PriorMED": med_train}, join_keys=join_keys
                ),
            ),
            ("model", _CodeLookupRegressor()),
        ]
    )
    pipe.fit(X_train, y_train["y_risk"])

    af = Autofit(task="regression", use_ensemble=False, table_keys=join_keys)
    af._fit_dtypes_ = dict(X_train.dtypes)
    af._fit_allnull_columns_ = []
    af._extra_fit_dtypes_ = {"PriorMED": dict(med_train.dtypes)}
    af._extra_fit_allnull_ = {"PriorMED": []}
    af.extra_tables_ = {"PriorMED": med_train}
    af.primary_table_name_ = MAIN_TABLE
    af.best_pipeline_ = pipe
    af.fitted_pipelines_ = {"001_baseline": pipe}
    af.final_experiments_ = ["001_baseline"]
    af.session_dir_ = str(session_dir / "experiments")
    af.train_target_ = ["y_risk", "PROGRESS", "PROGRESSDAY"]

    with open(session_dir / "model.pkl", "wb") as f:
        cloudpickle.dump(af, f)
    with open(session_dir / "train.pkl", "wb") as f:
        cloudpickle.dump(({MAIN_TABLE: X_train, "PriorMED": med_train}, y_train), f)
    write_model_versions(session_dir)

    metric_path = Path(__file__).resolve().parents[1] / "src/survfit_pfn/metrics/autofit_cindex_metric.py"
    metric_copy = session_dir / "harrell_cindex.py"
    metric_copy.write_bytes(metric_path.read_bytes())
    from autofit.core.evaluate import file_sha256

    (session_dir / "experiments" / "_budget.json").write_text(
        json.dumps(
            {
                "max_iterations": 5,
                "metric": "harrell_c_index",
                "metric_file": "harrell_cindex.py",
                "metric_sha256": file_sha256(metric_copy),
                "greater_is_better": True,
                "postprocess": None,
            }
        )
    )
    (exp_dir / "result.json").write_text(json.dumps({"status": "success"}))
    (session_dir / "experiments" / "experiments.jsonl").write_text(
        json.dumps(
            {
                "name": "baseline",
                "dir": str(exp_dir),
                "status": "success",
                "metrics": {"score": 1.0},
            }
        )
        + "\n"
    )
    (session_dir / "session.json").write_text(
        json.dumps({"data": {"target": ["y_risk", "PROGRESS", "PROGRESSDAY"]}})
    )
    return session_dir, X_train, med_train


def test_upstream_bug_leading_zero_codes_in_predict_and_lookup_tables(tmp_path: Path) -> None:
    """Prove stock `autofit.session.scoring` corrupts `'001'` -> `'1'`, while our fix preserves it."""
    session_dir, _, _ = _build_minimal_autofit_session(tmp_path)

    # New triage CSV batch contains ONLY digit-like codes ("001", "002") -> bare pd.read_csv parses as int64!
    new_patients = tmp_path / "day99_batch.csv"
    pd.DataFrame(
        {
            "USUBJID": ["p_new_1", "p_new_2"],
            "site_code": ["001", "002"],
            "age": [58.0, 49.0],
        }
    ).to_csv(new_patients, index=False)

    new_med = tmp_path / "PriorMED_new.csv"
    pd.DataFrame(
        {
            "USUBJID": ["p_new_1", "p_new_2"],
            "atccode": ["001", "003"],
        }
    ).to_csv(new_med, index=False)

    # 1. Stock Autofit `predict_csv` silently turns "001" into 1 -> "1" (unseen category -> -999.0 fallback!)
    buggy_out = tmp_path / "buggy_preds.csv"
    autofit_scoring.predict_csv(
        session_dir,
        new_patients,
        output=buggy_out,
        tables={"PriorMED": str(new_med)},
    )
    buggy_df = pd.read_csv(buggy_out)
    assert buggy_df.loc[0, "prediction"] == -999.0  # Both site_code "001" and atccode "001" corrupted!

    # 2. Fixed `fixed_predict_csv` & `fixed_lookup_tables` preserve "001" -> exact 0.85 + 0.50 = 1.35!
    fixed_out = tmp_path / "fixed_preds.csv"
    fixed_predict_csv(
        session_dir,
        new_patients,
        output=fixed_out,
        tables={"PriorMED": str(new_med)},
    )
    fixed_df = pd.read_csv(fixed_out)
    assert np.isclose(fixed_df.loc[0, "prediction"], 1.35)
    assert np.isclose(fixed_df.loc[1, "prediction"], -0.40)

    # 3. Also verify `fixed_score_csv` works on multi-column survival targets (where stock `score_csv` crashes with TypeError: unhashable type: 'list')
    labeled_test = tmp_path / "test_labeled.csv"
    pd.DataFrame(
        {
            "USUBJID": ["p_new_1", "p_new_2"],
            "site_code": ["001", "002"],
            "age": [58.0, 49.0],
            "y_risk": [0.9, -0.5],
            "PROGRESS": [1, 0],
            "PROGRESSDAY": [150.0, 950.0],
        }
    ).to_csv(labeled_test, index=False)

    scored = fixed_score_csv(
        session_dir, labeled_test, tables={"PriorMED": str(new_med)}
    )
    assert scored["metric"] == "harrell_c_index"
    assert scored["autofit"] == 1.0


def test_rank_greedy_ensemble_beats_scale_skewed_linear_blend(tmp_path: Path) -> None:
    """Prove ECDF rank blending rescues high-concordance narrow-scale survival models and is row-independent."""
    rng = np.random.default_rng(7)
    n = 300
    # Two orthogonal clinical risk axes: z1 (baseline tumor stage) + z2 (Day-99 longitudinal toxicity)
    z1 = rng.normal(0.0, 1.0, size=n)
    z2 = rng.normal(0.0, 1.0, size=n)
    true_latent = z1 + z2
    times = np.round(100.0 + 400.0 * np.exp(-0.65 * true_latent + rng.normal(0, 0.25, size=n)))
    events = (rng.uniform(0, 1, size=n) < 0.70).astype(int)
    y_df = pd.DataFrame({"y_risk": true_latent, "PROGRESS": events, "PROGRESSDAY": times})

    exp_root = tmp_path / "experiments"
    # Candidate 1: Captures z1 on a wide hazard scale (spread ~ 500.0, e.g. negated predicted survival days)
    d1 = exp_root / "001_wide_days_scale"
    d1.mkdir(parents=True)
    oof1 = (500.0 * (z1 + rng.normal(0, 0.35, size=n)))[None, :]
    np.save(d1 / "oof_preds.npy", oof1)
    (d1 / "result.json").write_text(json.dumps({"status": "success"}))

    # Candidate 2: Captures z2 on a unit deviance scale (spread ~ 0.5, 1000x smaller than max_size=50 can bridge linearly!)
    d2 = exp_root / "002_narrow_deviance_scale"
    d2.mkdir(parents=True)
    oof2 = (0.5 * (z2 + rng.normal(0, 0.35, size=n)))[None, :]
    np.save(d2 / "oof_preds.npy", oof2)
    (d2 / "result.json").write_text(json.dumps({"status": "success"}))

    def _metric(y_true: pd.DataFrame, y_pred: np.ndarray, y_proba: object = None) -> float:
        return harrell_cindex(y_true["PROGRESS"], y_true["PROGRESSDAY"], y_pred)

    summary, blender = rank_greedy_ensemble(_metric, y_df, exp_root, task="regression")
    assert summary is not None and blender is not None
    assert summary["score_rank_ensemble"] > summary["score_linear_ensemble"] + 0.04

    # Crucial invariance: ECDF rank blender produces identical prediction whether scoring 1 patient or 50 patients!
    test_p1 = rng.normal(0, 500.0, size=50)
    test_p2 = rng.normal(0, 0.5, size=50)
    batch_blend = blender.blend(
        {"001_wide_days_scale": test_p1, "002_narrow_deviance_scale": test_p2}
    )
    single_row_0 = blender.blend(
        {"001_wide_days_scale": test_p1[:1], "002_narrow_deviance_scale": test_p2[:1]}
    )
    assert np.isclose(batch_blend[0], single_row_0[0], atol=1e-12)


def test_upstream_bug_usage_limit_swallowed_in_evaluate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Prove stock `evaluate()` swallows `UsageLimitReached`, whereas our fix halts the session budget."""
    monkeypatch.setattr(autofit_eval, "_validate_model", lambda pipe: None)
    monkeypatch.setattr(autofit_eval.server_cv, "enabled", lambda: True)
    monkeypatch.setattr(autofit_eval.server_cv, "supported", lambda pipe: True)

    api_calls = 0

    def _raise_quota(*args: object, **kwargs: object) -> tuple[object, object]:
        nonlocal api_calls
        api_calls += 1
        raise UsageLimitReached(
            "the TabPFN API's token limit is used up: Monthly usage limit reached (15000000 tokens)"
        )

    monkeypatch.setattr(autofit_eval.server_cv, "cross_val_predict_splits", _raise_quota)

    X = pd.DataFrame({"site_code": ["001", "002"] * 10, "age": np.linspace(40.0, 75.0, 20)})
    y = pd.Series(np.linspace(-1.0, 1.0, 20), name="y_risk")
    pipe = Pipeline([("model", _CodeLookupRegressor())])

    # 1. Stock `autofit.core.evaluate.evaluate` swallows UsageLimitReached into status="error",
    # leaves `_budget.json` untouched, and lets subsequent experiments keep calling the depleted API.
    stock_exps = tmp_path / "stock_experiments"
    (stock_exps / "002_step").mkdir(parents=True)
    (stock_exps / "003_step").mkdir(parents=True)
    (stock_exps / "_budget.json").write_text(
        json.dumps({"max_iterations": 8, "metric": "rmse", "greater_is_better": False, "postprocess": None})
    )
    rec1 = autofit_eval.evaluate(
        pipe,
        X=X,
        y=y,
        task="regression",
        metric="rmse",
        experiment_name="step_002",
        experiment_dir=str(stock_exps / "002_step"),
        experiments_dir=str(stock_exps),
        log_path=str(stock_exps / "experiments.jsonl"),
        n_splits=2,
    )
    assert rec1["status"] == "error"
    assert "UsageLimitReached" in rec1["metrics"]["error"]
    assert "usage_limit_reached" not in json.loads((stock_exps / "_budget.json").read_text())

    # Because stock `evaluate()` neither raised nor locked `_budget.json`, step 003 runs and hits the API again!
    rec2 = autofit_eval.evaluate(
        pipe,
        X=X,
        y=y,
        task="regression",
        metric="rmse",
        experiment_name="step_003",
        experiment_dir=str(stock_exps / "003_step"),
        experiments_dir=str(stock_exps),
        log_path=str(stock_exps / "experiments.jsonl"),
        n_splits=2,
    )
    assert rec2["status"] == "error"
    assert api_calls == 2

    # 2. Fixed `fixed_evaluate_with_quota_halt` logs the record, marks `_budget.json`, raises
    # `UsageLimitReached`, and blocks any further experiment immediately with `BudgetExhausted`.
    fixed_exps = tmp_path / "fixed_experiments"
    (fixed_exps / "002_step").mkdir(parents=True)
    (fixed_exps / "003_step").mkdir(parents=True)
    (fixed_exps / "_budget.json").write_text(
        json.dumps({"max_iterations": 8, "metric": "rmse", "greater_is_better": False, "postprocess": None})
    )
    with pytest.raises(UsageLimitReached, match="Monthly usage limit reached"):
        fixed_evaluate_with_quota_halt(
            pipe,
            X=X,
            y=y,
            task="regression",
            metric="rmse",
            experiment_name="step_002",
            experiment_dir=str(fixed_exps / "002_step"),
            experiments_dir=str(fixed_exps),
            log_path=str(fixed_exps / "experiments.jsonl"),
            n_splits=2,
        )
    assert api_calls == 3
    saved_budget = json.loads((fixed_exps / "_budget.json").read_text())
    assert "Monthly usage limit reached" in saved_budget["usage_limit_reached"]

    # Any follow-up experiment call halts at `_check_budget` with ZERO additional API attempts!
    with pytest.raises(BudgetExhausted, match="TabPFN API token limit reached"):
        fixed_evaluate_with_quota_halt(
            pipe,
            X=X,
            y=y,
            task="regression",
            metric="rmse",
            experiment_name="step_003",
            experiment_dir=str(fixed_exps / "003_step"),
            experiments_dir=str(fixed_exps),
            log_path=str(fixed_exps / "experiments.jsonl"),
            n_splits=2,
        )
    assert api_calls == 3
