"""Offline integration tests for `autofit-codecomp` compiler and FastAPI Day-99 triage."""

from __future__ import annotations

import json
from pathlib import Path

import cloudpickle
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.pipeline import Pipeline

from autofit.core import Autofit, ExtraTablesTransformer
from autofit.session.sessions import MAIN_TABLE
from survfit_pfn.codecomp import (
    compile_kaggle_codecomp_notebook,
    compile_autofit_to_offline_bundle,
    save_offline_bundle,
)
from survfit_pfn.data import build_cdisc_day99_multitable_cohort
from survfit_pfn.survival.targets import (
    OutOfFoldSurvivalEncoder,
    make_stratified_survival_folds,
)
from survfit_pfn.triage import (
    Day99TriageEngine,
    SurvivalCalibrationState,
    create_triage_app,
)


class _DummyCloudEstimator(BaseEstimator, RegressorMixin):
    def fit(self, X: pd.DataFrame, y: pd.Series) -> _DummyCloudEstimator:
        num = pd.DataFrame(X).select_dtypes(include=["number"]).fillna(0.0)
        self.cols_ = list(num.columns)
        arr = num.to_numpy(dtype=float)
        target = np.asarray(y, dtype=float)
        # Simple ridge projection
        self.coef_ = np.linalg.lstsq(arr.T @ arr + 5.0 * np.eye(arr.shape[1]), arr.T @ target, rcond=None)[0]
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        num = pd.DataFrame(X).reindex(columns=self.cols_, fill_value=0.0).fillna(0.0)
        return num.to_numpy(dtype=float) @ self.coef_


class _SteeredDay99Features(ExtraTablesTransformer):
    """Quarantines `n_*` protocol counts and extracts Day 0 -> Day 99 clinical deterioration."""

    def build_features(
        self, X: pd.DataFrame, extra_tables: dict[str, pd.DataFrame]
    ) -> pd.DataFrame:
        df = X.copy()
        ecog = extra_tables["ECOG"].sort_values(["USUBJID", "ECOGDAY"])
        ecog_agg = ecog.groupby("USUBJID")["ECOG"].agg(ecog_first="first", ecog_last="last").reset_index()
        ecog_agg["ecog_delta"] = ecog_agg["ecog_last"] - ecog_agg["ecog_first"]

        qs1 = extra_tables["QS1"].sort_values(["USUBJID", "QSDAY"])
        qs1_agg = qs1.groupby("USUBJID")["QLQC30_GLOBAL"].agg(qol_first="first", qol_last="last").reset_index()
        qs1_agg["qol_drop"] = qs1_agg["qol_first"] - qs1_agg["qol_last"]

        df = df.merge(ecog_agg[["USUBJID", "ecog_delta"]], on="USUBJID", how="left")
        df = df.merge(qs1_agg[["USUBJID", "qol_drop"]], on="USUBJID", how="left")

        # Quarantine protocol visit counts & IDs
        drop_cols = [c for c in df.columns if c in ("USUBJID", "STUDYTYPE") or str(c).startswith("n_")]
        return df.drop(columns=drop_cols, errors="ignore")


def test_offline_transpiled_notebook_compilation_and_triage_api(tmp_path: Path) -> None:
    """Verify end-to-end transpilation -> Kaggle notebook generation -> FastAPI Day-99 triage alerts."""
    cohort = build_cdisc_day99_multitable_cohort(
        n_train_registry=180, n_test_registry=60, n_test_trial=70, random_state=123
    )
    folds = make_stratified_survival_folds(
        cohort.train_event, cohort.train_time, n_splits=4, random_state=123
    )
    enc = OutOfFoldSurvivalEncoder(method="deviance")
    y_oof = enc.fit_transform_oof(cohort.train_event, cohort.train_time, folds)

    # Create mock Autofit session directory with our steered multi-table pipeline
    exp_root = tmp_path / "experiments"
    exp_002 = exp_root / "002_steered_day99"
    exp_002.mkdir(parents=True)
    pipe = Pipeline(
        [
            (
                "day99",
                _SteeredDay99Features(
                    extra_tables=cohort.train_tables, join_keys=cohort.table_keys
                ),
            ),
            ("model", _DummyCloudEstimator()),
        ]
    )
    pipe.fit(cohort.train_main, y_oof["y_surv_risk"])
    with open(exp_002 / "pipeline.pkl", "wb") as f:
        cloudpickle.dump(pipe, f)
    (exp_002 / "train.py").write_text("# Steered Day-99 longitudinal pipeline\n")
    (exp_002 / "result.json").write_text(json.dumps({"status": "success"}))

    af = Autofit(task="regression", table_keys=cohort.table_keys)
    af._fit_dtypes_ = dict(cohort.train_main.dtypes)
    af._fit_allnull_columns_ = []
    af._extra_fit_dtypes_ = {k: dict(v.dtypes) for k, v in cohort.train_tables.items()}
    af._extra_fit_allnull_ = {k: [] for k in cohort.train_tables}
    af.session_dir_ = str(exp_root)
    af.final_experiments_ = ["002_steered_day99"]

    offline_bundle, m_transpiled, m_cox_only = compile_autofit_to_offline_bundle(
        af,
        cohort,
        folds,
        y_oof,
        selected_experiments=["002_steered_day99"],
    )
    assert m_transpiled.test_stratified_cindex > 0.62
    assert m_cox_only.test_stratified_cindex > 0.58

    bundle_pkl = save_offline_bundle(offline_bundle, tmp_path / "offline_bundle.pkl")
    nb_out = compile_kaggle_codecomp_notebook(
        session_dir=exp_root,
        selected_experiments=["002_steered_day99"],
        output_notebook_path=tmp_path / "kaggle_submission.ipynb",
        offline_bundle_pkl=bundle_pkl,
        metrics_summary=m_transpiled.to_dict(),
    )
    assert nb_out.is_file() and "submission.csv" in nb_out.read_text()

    # Test Day-99 Oncology Triage Engine + FastAPI REST endpoints
    cal = SurvivalCalibrationState.fit(
        offline_bundle.oof_ensemble_preds, cohort.train_event, cohort.train_time
    )
    demo_decisions = Day99TriageEngine(offline_bundle, cal).triage_dataframe(
        cohort.test_main.iloc[:12], cohort.test_tables
    )
    # Steered pipeline dropped all `n_*` columns, so protocol sensitivity MUST be identically 0.0!
    assert all(d["protocol_schedule_sensitivity"] == 0.0 for d in demo_decisions)

    engine = Day99TriageEngine(offline_bundle, cal, demo_patients=demo_decisions)
    client = TestClient(create_triage_app(engine))

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_html = client.get("/")
    assert r_html.status_code == 200 and "Day-99 Landmark Oncology Triage Board" in r_html.text

    sample_patient = cohort.test_main.iloc[0].to_dict()
    # Replace NaNs with None for JSON serialization
    sample_patient = {k: (None if pd.isna(v) else v) for k, v in sample_patient.items()}
    uid = sample_patient["USUBJID"]
    sample_tables = {
        k: df[df["USUBJID"] == uid].to_dict(orient="records")
        for k, df in cohort.test_tables.items()
    }
    r_triage = client.post(
        "/api/triage", json={"patient": sample_patient, "tables": sample_tables}
    )
    assert r_triage.status_code == 200
    body = r_triage.json()
    assert body["usubjid"] == uid
    assert body["decision_tier"] in (
        "CRITICAL_EARLY_RESTAGING",
        "ELEVATED_MONITORING",
        "STANDARD_SURVEILLANCE",
    )
    assert 0.0 < body["pfs_prob_day730"] <= body["pfs_prob_day365"] <= body["pfs_prob_day180"] < 1.0
