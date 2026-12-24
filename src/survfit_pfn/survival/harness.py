"""SurvFitHarness: Multi-table right-censored survival runner and baseline suite on Autofit + TabPFN-4."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cloudpickle
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from dotenv import load_dotenv
from lifelines import CoxPHFitter
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from autofit.core import Autofit, get_model
from autofit.core.evaluate import transform_steps
from autofit.session.sessions import MAIN_TABLE
from survfit_pfn.data.oncology_cohorts import SurvivalCohortBundle
from survfit_pfn.metrics import autofit_cindex_metric
from survfit_pfn.metrics.cindex import (
    harrell_cindex,
    stratified_harrell_cindex,
    uno_ipcw_cindex,
)
from survfit_pfn.survival.autofit_fixes import (
    EmpiricalCDFRankBlender,
    apply_autofit_runtime_patches,
    rank_greedy_ensemble,
)
from survfit_pfn.survival.targets import (
    CensoringReliabilityTransformer,
    OutOfFoldSurvivalEncoder,
    decode_event_and_reliability_from_deviance,
    make_stratified_survival_folds,
)

METRIC_FILE_PATH = Path(autofit_cindex_metric.__file__).resolve()


UNSTEERED_CONTEXT = (
    "Predict relative risk of earlier breast cancer progression after the Day-99 landmark "
    "(higher predicted value = earlier disease progression / shorter progression-free survival), "
    "evaluated by Harrell's Concordance Index (C-index)."
)


CLINICAL_STEERED_CONTEXT = """\
Clinical Oncology & Domain-Shift Steering Notes (Day-99 Landmark Breast Cancer PFS):

1. CRITICAL PROTOCOL-SHIFT QUARANTINE (`STUDYTYPE=2 -> STUDYTYPE=1`):
   All training patients come from an observational routine-care registry (`STUDYTYPE=2`),
   whereas deployment / hidden evaluation mixes registry patients with controlled clinical
   trials (`STUDYTYPE=1`). Visit-count and form-availability columns prefixed with `n_`
   (e.g. `n_vs_visits`, `n_ecog_checks`, `n_qol_forms`) and raw row counts per patient in
   `ECOG`/`VS`/`QS*` reflect unscheduled sick-visits in routine care (`STUDYTYPE=2`) that
   VANISH or REVERSE under fixed clinical-trial visit schedules (`STUDYTYPE=1`)!
   -> DROP all `n_*` columns, `STUDYTYPE`, and `USUBJID` (after joining extra tables), and
   DO NOT use raw visit counts per patient as features!

2. LONGITUDINAL DAY 0 -> DAY 99 DETERIORATION TRAJECTORIES (`ExtraTablesTransformer`):
   Instead of visit counts, extract physiological *change* up to Day 99 per `USUBJID`:
   - `ECOG`: last ECOG minus baseline (earliest) ECOG (`ecog_delta`), max ECOG by Day 99.
   - `QS1` / `QS2`: Day-99 minus baseline change in `QLQC30_GLOBAL` (drop = worsening),
     increase in `QLQC30_FATIGUE`, `QLQC30_PAIN`, and `BR23_SYS_THERAPY_SYMPTOMS`.
   - `VS`: percentage weight change `(last_weight - first_weight) / first_weight`, pulse
     rate change `(last_pulse - first_pulse)`, and last pulse-to-systolic-BP shock ratio.
   - `ECG`: max QTcF shift (`max(QTCF_MS) - first(QTCF_MS)`).
   - `PriorMED` / `PriorRAD` / `PriorSUR`: number of distinct prior therapy regimens (this
     is pre-treatment history, NOT visit schedule!), shortest prior endocrine therapy
     duration (`PTMEDENDDAY - PTMEDSTARTDAY`), whether any prior regimen ended due to
     `"PROGRESSION"` or best response `"PD"` (primary endocrine resistance), and residual
     surgical disease (`SURGERYRESIDIS != "R0"`).
   - Baseline biology ratios: `PGR_PCT / (ER_PCT + 5.0)`, `log1p(LDH_BASE)`, `log1p(CA153_BASE)`,
     and metastatic burden composite (`LIVER_METS`, `VISCERAL_METS`, `BONE_ONLY_METS`).

3. RIGHT-CENSORING RELIABILITY IN TABPFN-4 (`label_reliability_column`):
   The target `y_surv_risk` is an out-of-fold deviance-stabilized survival risk whose float64
   `1e-5` parity marks observed events vs right-censored follow-ups. You can weight ambiguous
   early-censored dropouts down in TabPFN-4 with a final step right before `get_model`:
   - `is_event = (np.abs(np.round(np.asarray(y, dtype=np.float64) * 1e5).astype(np.int64)) % 2) == 1`
   - `trust = np.where(is_event, 1.0, np.clip(1.0 - np.exp(-0.5 * np.square(np.minimum(y, 0.0))), 0.12, 1.0))`
   Add `trust` in `fit_transform(X, y)`, emit `trust=1.0` in `transform(X)`, and pass
   `get_model("tabpfn-regressor", label_reliability_column="trust")`.
"""


def ensure_tabpfn_env() -> bool:
    """Load `TABPFN_TOKEN` from `~/.env` or `./.env` if not already in `os.environ`."""
    for env_path in (Path.cwd() / ".env", Path.home() / ".env"):
        if env_path.is_file():
            load_dotenv(env_path, override=False)
    return bool(os.environ.get("TABPFN_TOKEN"))


@dataclass
class EvaluationMetrics:
    """Comprehensive survival concordance breakdown across CV and Registry/Trial strata."""

    model_name: str
    cv_cindex: float
    test_stratified_cindex: float
    test_registry_cindex: float
    test_trial_cindex: float
    test_overall_cindex: float
    test_uno_ipcw_cindex: float
    wall_time_s: float
    extra: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "cv_cindex": round(self.cv_cindex, 5),
            "test_stratified_cindex": round(self.test_stratified_cindex, 5),
            "test_registry_cindex": round(self.test_registry_cindex, 5),
            "test_trial_cindex": round(self.test_trial_cindex, 5),
            "test_overall_cindex": round(self.test_overall_cindex, 5),
            "test_uno_ipcw_cindex": round(self.test_uno_ipcw_cindex, 5),
            "wall_time_s": round(self.wall_time_s, 2),
            **self.extra,
        }


def score_predictions_on_bundle(
    model_name: str,
    bundle: SurvivalCohortBundle,
    oof_preds: np.ndarray,
    test_preds: np.ndarray,
    wall_time_s: float,
    extra: dict[str, Any] | None = None,
) -> EvaluationMetrics:
    """Compute CV C-index, Stratified Registry+Trial Test C-index, per-stratum C-index, and Uno IPCW."""
    cv_c = harrell_cindex(bundle.train_event, bundle.train_time, oof_preds)
    strat_c = stratified_harrell_cindex(
        bundle.test_event, bundle.test_time, test_preds, stratum=bundle.test_studytype
    )
    reg_mask = bundle.test_studytype == 2
    trl_mask = bundle.test_studytype == 1
    reg_c = (
        harrell_cindex(
            bundle.test_event[reg_mask],
            bundle.test_time[reg_mask],
            test_preds[reg_mask],
        )
        if reg_mask.sum() >= 2
        else strat_c
    )
    trl_c = (
        harrell_cindex(
            bundle.test_event[trl_mask],
            bundle.test_time[trl_mask],
            test_preds[trl_mask],
        )
        if trl_mask.sum() >= 2
        else strat_c
    )
    overall_c = harrell_cindex(bundle.test_event, bundle.test_time, test_preds)
    uno_c = uno_ipcw_cindex(
        bundle.train_event,
        bundle.train_time,
        bundle.test_event,
        bundle.test_time,
        test_preds,
    )
    return EvaluationMetrics(
        model_name=model_name,
        cv_cindex=cv_c,
        test_stratified_cindex=strat_c,
        test_registry_cindex=reg_c,
        test_trial_cindex=trl_c,
        test_overall_cindex=overall_c,
        test_uno_ipcw_cindex=uno_c,
        wall_time_s=wall_time_s,
        extra=extra or {},
    )


def _tabularize_for_classical_baselines(
    main_df: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    id_col: str = "USUBJID",
    drop_protocol_counts: bool = False,
) -> pd.DataFrame:
    """Create standard flat numeric/one-hot features (including generic table summary stats) for Cox/GBDT."""
    df = main_df.copy()
    if tables:
        for tname, tbl in tables.items():
            if id_col not in tbl.columns or tbl.empty:
                continue
            num_cols = [
                c
                for c in tbl.select_dtypes(include=["number"]).columns
                if c != id_col and not str(c).endswith("DAY")
            ]
            if num_cols:
                agg = tbl.groupby(id_col)[num_cols].agg(["mean", "min", "max", "last"])
                agg.columns = [f"{tname}_{c}_{stat}" for c, stat in agg.columns]
                df = df.merge(agg.reset_index(), on=id_col, how="left")
            if not drop_protocol_counts:
                cnt = tbl.groupby(id_col).size().rename(f"{tname}_row_count").reset_index()
                df = df.merge(cnt, on=id_col, how="left")

    drop_cols = [c for c in (id_col, "STUDYTYPE", "fold") if c in df.columns]
    if drop_protocol_counts:
        drop_cols.extend([c for c in df.columns if str(c).startswith("n_")])
    return df.drop(columns=list(dict.fromkeys(drop_cols)), errors="ignore")


def evaluate_classical_survival_baselines(
    bundle: SurvivalCohortBundle,
    folds: np.ndarray,
    y_oof_df: pd.DataFrame,
    drop_protocol_counts: bool = False,
) -> list[EvaluationMetrics]:
    """Run CoxPH, XGBoost (`survival:cox`), XGBoost (`survival:aft`), and LightGBM on locked folds."""
    suffix = " (Protocol-Clean)" if drop_protocol_counts else " (Raw Schema)"
    X_tr_raw = _tabularize_for_classical_baselines(
        bundle.train_main, bundle.train_tables, bundle.id_col, drop_protocol_counts
    )
    X_te_raw = _tabularize_for_classical_baselines(
        bundle.test_main, bundle.test_tables, bundle.id_col, drop_protocol_counts
    )

    num_cols = list(X_tr_raw.select_dtypes(include=["number"]).columns)
    cat_cols = [c for c in X_tr_raw.columns if c not in num_cols]

    pre = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        (
                            "ohe",
                            OneHotEncoder(
                                drop="first",
                                handle_unknown="ignore",
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                cat_cols,
            ),
        ]
    )

    n_tr = len(X_tr_raw)
    n_te = len(X_te_raw)
    uniq_folds = sorted(int(f) for f in np.unique(folds) if f >= 0)
    results: list[EvaluationMetrics] = []

    # 1. Penalized Cox Proportional Hazards (`lifelines.CoxPHFitter`)
    t0 = time.perf_counter()
    oof_cox = np.zeros(n_tr, dtype=float)
    te_cox_folds = np.zeros((len(uniq_folds), n_te), dtype=float)
    for k_idx, f_val in enumerate(uniq_folds):
        val_m = folds == f_val
        tr_m = ~val_m
        Xt_tr = pre.fit_transform(X_tr_raw.iloc[tr_m])
        Xt_va = pre.transform(X_tr_raw.iloc[val_m])
        Xt_te = pre.transform(X_te_raw)
        # Drop near-zero-variance features (e.g. fixed 3-visit ECG_row_count) to prevent singular Hessian
        keep_mask = np.std(Xt_tr, axis=0) > 1e-4
        Xt_tr_c = Xt_tr[:, keep_mask]
        Xt_va_c = Xt_va[:, keep_mask]
        Xt_te_c = Xt_te[:, keep_mask]
        cols = [f"f_{j}" for j in range(Xt_tr_c.shape[1])]
        df_c = pd.DataFrame(Xt_tr_c, columns=cols)
        df_c["T"] = bundle.train_time[tr_m]
        df_c["E"] = bundle.train_event[tr_m]
        cph = CoxPHFitter(penalizer=0.35)
        cph.fit(df_c, duration_col="T", event_col="E")
        oof_cox[val_m] = cph.predict_log_partial_hazard(pd.DataFrame(Xt_va_c, columns=cols)).to_numpy()
        te_cox_folds[k_idx] = cph.predict_log_partial_hazard(pd.DataFrame(Xt_te_c, columns=cols)).to_numpy()
    results.append(
        score_predictions_on_bundle(
            f"Penalized CoxPH{suffix}",
            bundle,
            oof_cox,
            te_cox_folds.mean(axis=0),
            time.perf_counter() - t0,
        )
    )

    # 2. XGBoost (`survival:cox`)
    t0 = time.perf_counter()
    y_cox_signed = np.where(bundle.train_event == 1, bundle.train_time, -bundle.train_time)
    oof_xgb_cox = np.zeros(n_tr, dtype=float)
    te_xgb_cox = np.zeros((len(uniq_folds), n_te), dtype=float)
    for k_idx, f_val in enumerate(uniq_folds):
        val_m = folds == f_val
        tr_m = ~val_m
        Xt_tr = pre.fit_transform(X_tr_raw.iloc[tr_m])
        Xt_va = pre.transform(X_tr_raw.iloc[val_m])
        Xt_te = pre.transform(X_te_raw)
        dtr = xgb.DMatrix(Xt_tr, label=y_cox_signed[tr_m])
        dva = xgb.DMatrix(Xt_va)
        dte = xgb.DMatrix(Xt_te)
        bst = xgb.train(
            {
                "objective": "survival:cox",
                "eval_metric": "cox-nloglik",
                "max_depth": 3,
                "eta": 0.04,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_lambda": 3.0,
                "seed": 42 + f_val,
                "verbosity": 0,
            },
            dtr,
            num_boost_round=160,
        )
        # output_margin=True returns log hazard ratio (avoiding exp overflow)
        oof_xgb_cox[val_m] = bst.predict(dva, output_margin=True)
        te_xgb_cox[k_idx] = bst.predict(dte, output_margin=True)
    results.append(
        score_predictions_on_bundle(
            f"XGBoost survival:cox{suffix}",
            bundle,
            oof_xgb_cox,
            te_xgb_cox.mean(axis=0),
            time.perf_counter() - t0,
        )
    )

    # 3. XGBoost (`survival:aft` — Accelerated Failure Time; negate predicted log-time for risk!)
    t0 = time.perf_counter()
    oof_xgb_aft = np.zeros(n_tr, dtype=float)
    te_xgb_aft = np.zeros((len(uniq_folds), n_te), dtype=float)
    y_lower = bundle.train_time.astype(float)
    y_upper = np.where(bundle.train_event == 1, bundle.train_time.astype(float), np.inf)
    for k_idx, f_val in enumerate(uniq_folds):
        val_m = folds == f_val
        tr_m = ~val_m
        Xt_tr = pre.fit_transform(X_tr_raw.iloc[tr_m])
        Xt_va = pre.transform(X_tr_raw.iloc[val_m])
        Xt_te = pre.transform(X_te_raw)
        dtr = xgb.DMatrix(Xt_tr)
        dtr.set_float_info("label_lower_bound", y_lower[tr_m])
        dtr.set_float_info("label_upper_bound", y_upper[tr_m])
        bst = xgb.train(
            {
                "objective": "survival:aft",
                "eval_metric": "aft-nloglik",
                "aft_loss_distribution": "normal",
                "aft_loss_distribution_scale": 1.2,
                "max_depth": 3,
                "eta": 0.04,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_lambda": 3.0,
                "seed": 42 + f_val,
                "verbosity": 0,
            },
            dtr,
            num_boost_round=160,
        )
        oof_xgb_aft[val_m] = -bst.predict(xgb.DMatrix(Xt_va), output_margin=True)
        te_xgb_aft[k_idx] = -bst.predict(xgb.DMatrix(Xt_te), output_margin=True)
    results.append(
        score_predictions_on_bundle(
            f"XGBoost survival:aft{suffix}",
            bundle,
            oof_xgb_aft,
            te_xgb_aft.mean(axis=0),
            time.perf_counter() - t0,
        )
    )

    # 4. Tuned LightGBM on SurvFit OOF Deviance + Censoring Reliability sample_weight
    t0 = time.perf_counter()
    oof_lgb = np.zeros(n_tr, dtype=float)
    te_lgb = np.zeros((len(uniq_folds), n_te), dtype=float)
    y_dev = y_oof_df["y_surv_risk"].to_numpy(dtype=float)
    _, row_w = decode_event_and_reliability_from_deviance(y_dev)
    for k_idx, f_val in enumerate(uniq_folds):
        val_m = folds == f_val
        tr_m = ~val_m
        Xt_tr = pre.fit_transform(X_tr_raw.iloc[tr_m])
        Xt_va = pre.transform(X_tr_raw.iloc[val_m])
        Xt_te = pre.transform(X_te_raw)
        reg = lgb.LGBMRegressor(
            n_estimators=180,
            learning_rate=0.035,
            num_leaves=15,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2.0,
            random_state=42 + f_val,
            verbose=-1,
        )
        reg.fit(Xt_tr, y_dev[tr_m], sample_weight=row_w[tr_m])
        oof_lgb[val_m] = reg.predict(Xt_va)
        te_lgb[k_idx] = reg.predict(Xt_te)
    results.append(
        score_predictions_on_bundle(
            f"LightGBM + SurvFit Deviance/IPCW{suffix}",
            bundle,
            oof_lgb,
            te_lgb.mean(axis=0),
            time.perf_counter() - t0,
        )
    )

    return results


def evaluate_naive_vs_survfit_tabpfn4_ablations(
    bundle: SurvivalCohortBundle,
    folds: np.ndarray,
    y_oof_df: pd.DataFrame,
    drop_protocol_counts: bool = True,
) -> list[EvaluationMetrics]:
    """Compare stock single-column TabPFN-4 targets against SurvFit-PFN Deviance + Reliability on TabPFN-4 API."""
    ensure_tabpfn_env()
    X_tr = bundle.train_main.drop(
        columns=[
            c
            for c in [bundle.id_col, "STUDYTYPE", *(c for c in bundle.train_main.columns if drop_protocol_counts and str(c).startswith("n_"))]
            if c in bundle.train_main.columns
        ]
    )
    X_te = bundle.test_main.drop(
        columns=[
            c
            for c in [bundle.id_col, "STUDYTYPE", *(c for c in bundle.test_main.columns if drop_protocol_counts and str(c).startswith("n_"))]
            if c in bundle.test_main.columns
        ]
    )

    uniq_folds = sorted(int(f) for f in np.unique(folds) if f >= 0)
    n_tr, n_te = len(X_tr), len(X_te)
    out: list[EvaluationMetrics] = []

    # Ablation A: Naive Binary Classification (`--target PROGRESS` — ignores timing & censoring duration)
    t0 = time.perf_counter()
    oof_bin = np.zeros(n_tr, dtype=float)
    te_bin = np.zeros((len(uniq_folds), n_te), dtype=float)
    for k_idx, f_val in enumerate(uniq_folds):
        val_m = folds == f_val
        tr_m = ~val_m
        clf = get_model("tabpfn", random_state=f_val)
        clf.fit(X_tr.iloc[tr_m], bundle.train_event[tr_m])
        oof_bin[val_m] = clf.predict_proba(X_tr.iloc[val_m])[:, 1]
        te_bin[k_idx] = clf.predict_proba(X_te)[:, 1]
    out.append(
        score_predictions_on_bundle(
            "Naive TabPFN-4 Classifier (--target PROGRESS)",
            bundle,
            oof_bin,
            te_bin.mean(axis=0),
            time.perf_counter() - t0,
        )
    )

    # Ablation B: Naive Time Regression (`--target -PROGRESSDAY` — treats censoring days as progression events!)
    t0 = time.perf_counter()
    oof_time = np.zeros(n_tr, dtype=float)
    te_time = np.zeros((len(uniq_folds), n_te), dtype=float)
    for k_idx, f_val in enumerate(uniq_folds):
        val_m = folds == f_val
        tr_m = ~val_m
        reg = get_model("tabpfn-regressor", random_state=f_val)
        reg.fit(X_tr.iloc[tr_m], -bundle.train_time[tr_m])
        oof_time[val_m] = reg.predict(X_tr.iloc[val_m])
        te_time[k_idx] = reg.predict(X_te)
    out.append(
        score_predictions_on_bundle(
            "Naive TabPFN-4 Regressor (--target -PROGRESSDAY)",
            bundle,
            oof_time,
            te_time.mean(axis=0),
            time.perf_counter() - t0,
        )
    )

    # Ablation C: SurvFit-PFN TabPFN-4 (OOF Deviance Risk, unweighted)
    t0 = time.perf_counter()
    y_dev = y_oof_df["y_surv_risk"]
    oof_dev = np.zeros(n_tr, dtype=float)
    te_dev = np.zeros((len(uniq_folds), n_te), dtype=float)
    for k_idx, f_val in enumerate(uniq_folds):
        val_m = folds == f_val
        tr_m = ~val_m
        reg = get_model("tabpfn-regressor", random_state=f_val)
        reg.fit(X_tr.iloc[tr_m], y_dev.iloc[tr_m])
        oof_dev[val_m] = reg.predict(X_tr.iloc[val_m])
        te_dev[k_idx] = reg.predict(X_te)
    out.append(
        score_predictions_on_bundle(
            "SurvFit-PFN Zero-Shot TabPFN-4 (Baseline Table, Deviance)",
            bundle,
            oof_dev,
            te_dev.mean(axis=0),
            time.perf_counter() - t0,
        )
    )

    # Ablation D: SurvFit-PFN TabPFN-4 (OOF Deviance Risk + Censoring `label_reliability`)
    t0 = time.perf_counter()
    oof_rel = np.zeros(n_tr, dtype=float)
    te_rel = np.zeros((len(uniq_folds), n_te), dtype=float)
    for k_idx, f_val in enumerate(uniq_folds):
        val_m = folds == f_val
        tr_m = ~val_m
        pipe = Pipeline(
            [
                ("trust", CensoringReliabilityTransformer(min_reliability=0.12)),
                ("model", get_model("tabpfn-regressor", label_reliability_column="__surv_trust__", random_state=f_val)),
            ]
        )
        pipe.fit(X_tr.iloc[tr_m], y_dev.iloc[tr_m])
        oof_rel[val_m] = pipe.predict(X_tr.iloc[val_m])
        te_rel[k_idx] = pipe.predict(X_te)
    out.append(
        score_predictions_on_bundle(
            "SurvFit-PFN Zero-Shot TabPFN-4 (Deviance + Censoring label_reliability)",
            bundle,
            oof_rel,
            te_rel.mean(axis=0),
            time.perf_counter() - t0,
        )
    )
    return out


@dataclass
class AutofitSurvivalRunResult:
    """Artifacts and scores from a live Autofit agent survival session."""

    label: str
    autofit_model: Autofit
    working_dir: Path
    experiments_dir: Path
    report_html_path: Path
    oof_linear_preds: np.ndarray
    oof_rank_preds: np.ndarray
    test_linear_preds: np.ndarray
    test_rank_preds: np.ndarray
    rank_blender: EmpiricalCDFRankBlender | None
    rank_summary: dict[str, Any] | None
    metrics_linear: EvaluationMetrics
    metrics_rank: EvaluationMetrics
    experiment_records: list[dict[str, Any]]


def _predict_test_with_rank_blender(
    af: Autofit,
    blender: EmpiricalCDFRankBlender,
    X_train_full: pd.DataFrame | dict[str, pd.DataFrame],
    y_train_full: pd.DataFrame,
    X_test_input: pd.DataFrame | dict[str, pd.DataFrame],
) -> np.ndarray:
    """Predict test rows with every member selected by `rank_greedy_ensemble` and ECDF-rank-blend."""
    exp_dir = Path(af.session_dir_)
    fitted_cache = dict(getattr(af, "fitted_pipelines_", {}) or {})
    from autofit.core.autofit import _align_to_fit_dtypes, _object_columns
    from autofit.core.data import canonical_frame

    X_te_main, extra_te = af._resolve_predict_input(X_test_input)
    X_te_clean = X_te_main.drop(columns=[c for c in X_te_main.columns if str(c).lower() == "fold"], errors="ignore")
    X_te_clean = _align_to_fit_dtypes(
        canonical_frame(X_te_clean, str_cols=_object_columns(af._fit_dtypes_)),
        af._fit_dtypes_,
        af._fit_allnull_columns_,
    )

    X_tr_main, extra_tr = af._resolve_predict_input(X_train_full)
    X_tr_clean = X_tr_main.drop(columns=[c for c in X_tr_main.columns if str(c).lower() == "fold"], errors="ignore")
    X_tr_clean = _align_to_fit_dtypes(
        canonical_frame(X_tr_clean, str_cols=_object_columns(af._fit_dtypes_)),
        af._fit_dtypes_,
        af._fit_allnull_columns_,
    )
    y_col0 = y_train_full.iloc[:, 0]

    member_preds: dict[str, np.ndarray] = {}
    for name in blender.weights:
        if name in fitted_cache:
            pipe = fitted_cache[name]
            af._update_pipeline_tables(pipe, extra_te)
            member_preds[name] = Autofit._pipeline_predict(pipe, X_te_clean, method="predict")
            af._update_pipeline_tables(pipe, extra_tr)
        else:
            pkl_path = exp_dir / name / "pipeline.pkl"
            with open(pkl_path, "rb") as f:
                pipe = cloudpickle.load(f)
            af._update_pipeline_tables(pipe, extra_tr)
            pipe.fit(X_tr_clean, y_col0)
            af._update_pipeline_tables(pipe, extra_te)
            member_preds[name] = Autofit._pipeline_predict(pipe, X_te_clean, method="predict")
    return blender.blend(member_preds)


def run_live_autofit_survival_session(
    bundle: SurvivalCohortBundle,
    folds: np.ndarray,
    y_oof_df: pd.DataFrame,
    *,
    session_root: Path,
    run_slug: str,
    context: str,
    drop_columns: list[str] | None = None,
    max_iterations: int = 8,
    agent_model: str = "claude-opus-5-5",
    effort: str = "medium",
    use_portfolio: bool = False,
    reuse_if_complete: bool = True,
) -> AutofitSurvivalRunResult:
    """Run a live end-to-end Autofit coding-agent session on a multi-table survival cohort."""
    ensure_tabpfn_env()
    apply_autofit_runtime_patches()

    work_dir = (session_root / run_slug).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    report_path = work_dir / f"autofit-report-{run_slug}.html"
    already_done = reuse_if_complete and report_path.is_file()

    to_drop = [c for c in (drop_columns or []) if c != bundle.id_col]
    X_tr_main = bundle.train_main.drop(columns=to_drop, errors="ignore").copy()
    X_te_main = bundle.test_main.drop(columns=to_drop, errors="ignore").copy()
    X_tr_main["fold"] = folds

    if bundle.train_tables:
        X_fit: pd.DataFrame | dict[str, pd.DataFrame] = {
            MAIN_TABLE: X_tr_main,
            **bundle.train_tables,
        }
        X_test: pd.DataFrame | dict[str, pd.DataFrame] = {
            MAIN_TABLE: X_te_main,
            **bundle.test_tables,
        }
    else:
        # Single-table cohort: drop ID column upfront so baseline/agent focus on clinical features
        X_fit = X_tr_main.drop(columns=[bundle.id_col], errors="ignore")
        X_test = X_te_main.drop(columns=[bundle.id_col], errors="ignore")

    t0 = time.perf_counter()
    af = Autofit(
        max_iterations=0 if already_done else max_iterations,
        task="regression",
        metric_file=None if already_done else str(METRIC_FILE_PATH),
        model=agent_model,
        effort=effort,
        working_dir=None if already_done else str(work_dir),
        continue_from=str(work_dir) if already_done else None,
        table_keys=bundle.table_keys or None,
        generate_report=True,
        report_path=str(report_path),
        report_model=None,  # Fast deterministic template summary without extra LLM wait
        use_portfolio=use_portfolio,
    )
    af.fit(X_fit, y_oof_df, context=context)
    wall_s = time.perf_counter() - t0

    exp_dir = Path(af.session_dir_)
    records: list[dict[str, Any]] = []
    log_file = exp_dir / "experiments.jsonl"
    if log_file.is_file():
        for line in log_file.read_text().strip().splitlines():
            if line.strip():
                records.append(json.loads(line))

    # Extract Autofit's own linear ensemble OOF predictions & test predictions
    ens_oof_path = exp_dir / "best_ensemble_oof_preds.npy"
    sng_oof_path = exp_dir / "best_single_oof_preds.npy"
    if ens_oof_path.is_file():
        arr = np.load(ens_oof_path)
        oof_linear = arr[0] if arr.ndim == 2 else arr.reshape(-1)
    elif sng_oof_path.is_file():
        arr = np.load(sng_oof_path)
        oof_linear = arr[0] if arr.ndim == 2 else arr.reshape(-1)
    else:
        arr = np.load(next(exp_dir.glob("*/oof_preds.npy")))
        oof_linear = arr[0] if arr.ndim == 2 else arr.reshape(-1)

    test_linear = af.predict(X_test)

    # Now compute Rank-Space Greedy Ensemble + ECDF Rank Blender over all experiments!
    rank_summary, rank_blender = rank_greedy_ensemble(
        autofit_cindex_metric.score,
        y_oof_df,
        exp_dir,
        task="regression",
    )
    if rank_summary is not None and rank_blender is not None:
        oof_rank = rank_summary["oof_rank_blend"][0]
        test_rank = _predict_test_with_rank_blender(
            af, rank_blender, X_fit, y_oof_df, X_test
        )
    else:
        oof_rank = oof_linear
        test_rank = test_linear

    metrics_lin = score_predictions_on_bundle(
        f"Autofit ({run_slug}, Linear Blend)",
        bundle,
        oof_linear,
        test_linear,
        wall_s,
        extra={
            "n_experiments": len(records),
            "final_experiments": getattr(af, "final_experiments_", []),
        },
    )
    metrics_rnk = score_predictions_on_bundle(
        f"Autofit ({run_slug}, ECDF Rank Blend)",
        bundle,
        oof_rank,
        test_rank,
        wall_s,
        extra={
            "n_experiments": len(records),
            "rank_weights": rank_summary["weights_rank"] if rank_summary else {},
        },
    )

    return AutofitSurvivalRunResult(
        label=run_slug,
        autofit_model=af,
        working_dir=work_dir,
        experiments_dir=exp_dir,
        report_html_path=report_path,
        oof_linear_preds=oof_linear,
        oof_rank_preds=oof_rank,
        test_linear_preds=test_linear,
        test_rank_preds=test_rank,
        rank_blender=rank_blender,
        rank_summary=rank_summary,
        metrics_linear=metrics_lin,
        metrics_rank=metrics_rnk,
        experiment_records=records,
    )
