"""Run full SurvFit-PFN benchmarks: real Rotterdam->GBSG2 clinical validation, 9-table Day-99 steering on SIMULATED data & offline transpilation."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import cloudpickle
import numpy as np
import pandas as pd

from autofit.session.sessions import MAIN_TABLE
from survfit_pfn.codecomp import (
    compile_autofit_to_offline_bundle,
    save_offline_bundle,
)
from survfit_pfn.data import (
    SurvivalCohortBundle,
    build_cdisc_day99_multitable_cohort,
    detect_protocol_schedule_columns,
    load_rotterdam_gbsg2_benchmark,
)
from survfit_pfn.survival import (
    CLINICAL_STEERED_CONTEXT,
    UNSTEERED_CONTEXT,
    OutOfFoldSurvivalEncoder,
    ensure_tabpfn_env,
    evaluate_classical_survival_baselines,
    evaluate_naive_vs_survfit_tabpfn4_ablations,
    make_stratified_survival_folds,
    run_live_autofit_survival_session,
)
from survfit_pfn.triage import Day99TriageEngine, SurvivalCalibrationState

ROOT = Path(__file__).resolve().parents[1]
SESSION_ROOT = ROOT / ".autofit_sessions"
OUTPUTS_DIR = ROOT / "outputs"
REPORTS_DIR = OUTPUTS_DIR / "reports"


ROTTERDAM_CLINICAL_CONTEXT = """\
Real Breast Cancer Registry-to-Trial Prognostic Modeling (`Rotterdam -> GBSG2`, Day-99 Landmark):
- Training cohort is an observational routine-care breast cancer registry (`Rotterdam`), evaluated
  on both held-out registry patients and an external randomized clinical trial (`GBSG2`).
- `regimen_code` carries registry-specific chemotherapy coding (`"02A"`, `"000"`) absent from `GBSG2`;
  prefer biological tumor burden and receptor ratios over registry coding artifacts.
- Engineer established oncology prognostic transforms:
  1. Log-transformed positive lymph node burden `log1p(pos_nodes)` and St. Gallen nodal risk tiers (`0`, `1-3`, `4-9`, `>=10`).
  2. Hormone receptor balance `log1p(pgr_fmol) - log1p(er_fmol)`, `pgr_fmol / (er_fmol + 10.0)`, and double-negative ER/PgR indicator (`er_fmol < 10` and `pgr_fmol < 10`).
  3. Nottingham-like Prognostic Index proxy: `0.02 * tumor_size_mm_est + tumor_grade + np.minimum(pos_nodes, 4)`.
  4. Right-censoring exposure `label_reliability_column="trust"` before `get_model("tabpfn-regressor", label_reliability_column="trust")` decoded from `y`:
     `is_ev = (np.abs(np.round(np.asarray(y, dtype=np.float64) * 1e5).astype(np.int64)) % 2) == 1`
     `trust = np.where(is_ev, 1.0, np.clip(1.0 - np.exp(-0.5 * np.square(np.minimum(y, 0.0))), 0.12, 1.0))`
"""


def _summarize_autofit_experiments(records: list[dict[str, Any]], exp_dir: Path) -> list[dict[str, Any]]:
    out = []
    for idx, rec in enumerate(records, start=1):
        dname = Path(rec.get("dir") or "").name
        train_py = exp_dir / dname / "train.py" if dname else None
        out.append(
            {
                "step": idx,
                "name": rec.get("name"),
                "dir": dname,
                "status": rec.get("status"),
                "cv_cindex": rec.get("metrics", {}).get("score"),
                "cv_ensemble_linear": rec.get("metrics", {}).get("score_ensemble"),
                "runtime_s": rec.get("metrics", {}).get("runtime_s"),
                "description": rec.get("description", ""),
                "has_script": bool(train_py and train_py.is_file()),
            }
        )
    return out


def run_study1_rotterdam_to_gbsg2(
    agent_model: str,
    max_iterations: int,
) -> dict[str, Any]:
    print("\n=== STUDY 1: Real Breast Cancer Registry (Rotterdam) -> Clinical Trial (GBSG2) ===", flush=True)
    bundle = load_rotterdam_gbsg2_benchmark()
    folds = make_stratified_survival_folds(
        bundle.train_event, bundle.train_time, n_splits=5, random_state=42
    )
    enc = OutOfFoldSurvivalEncoder(method="deviance")
    y_oof = enc.fit_transform_oof(bundle.train_event, bundle.train_time, folds)

    classical = evaluate_classical_survival_baselines(
        bundle, folds, y_oof, drop_protocol_counts=False
    )
    for m in classical:
        print(f"  [Classical] {m.model_name}: CV={m.cv_cindex:.4f} | Test Stratified={m.test_stratified_cindex:.4f} (Trial={m.test_trial_cindex:.4f}, Reg={m.test_registry_cindex:.4f})", flush=True)

    tabpfn_ablations = evaluate_naive_vs_survfit_tabpfn4_ablations(
        bundle, folds, y_oof, drop_protocol_counts=False
    )
    for m in tabpfn_ablations:
        print(f"  [TabPFN-4 ] {m.model_name}: CV={m.cv_cindex:.4f} | Test Stratified={m.test_stratified_cindex:.4f} (Trial={m.test_trial_cindex:.4f}, Reg={m.test_registry_cindex:.4f})", flush=True)

    slug = "rotterdam_gbsg2_clinical"
    af_res = run_live_autofit_survival_session(
        bundle,
        folds,
        y_oof,
        session_root=SESSION_ROOT,
        run_slug=slug,
        context=ROTTERDAM_CLINICAL_CONTEXT,
        drop_columns=["STUDYTYPE", "regimen_code"],
        max_iterations=max_iterations,
        agent_model=agent_model,
        effort="medium",
        use_portfolio=False,
    )
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    if af_res.report_html_path.is_file():
        shutil.copy2(af_res.report_html_path, REPORTS_DIR / af_res.report_html_path.name)
    scripts_out = OUTPUTS_DIR / "autofit_scripts"
    scripts_out.mkdir(parents=True, exist_ok=True)
    for p in sorted(af_res.experiments_dir.glob("*/train.py")):
        shutil.copy2(p, scripts_out / f"rotterdam__{p.parent.name}.py")

    print(
        f"  [Autofit  ] {af_res.metrics_rank.model_name}: CV={af_res.metrics_rank.cv_cindex:.4f} | "
        f"Test Stratified={af_res.metrics_rank.test_stratified_cindex:.4f} "
        f"(Trial={af_res.metrics_rank.test_trial_cindex:.4f}, Reg={af_res.metrics_rank.test_registry_cindex:.4f})",
        flush=True,
    )

    return {
        "cohort": {
            "name": bundle.name,
            "n_train_registry": len(bundle.train_main),
            "n_test_total": len(bundle.test_main),
            "n_test_registry": int((bundle.test_studytype == 2).sum()),
            "n_test_trial": int((bundle.test_studytype == 1).sum()),
            "train_event_rate": round(float(bundle.train_event.mean()), 4),
            "test_event_rate": round(float(bundle.test_event.mean()), 4),
        },
        "models": [
            *[m.to_dict() for m in classical],
            *[m.to_dict() for m in tabpfn_ablations],
            af_res.metrics_linear.to_dict(),
            af_res.metrics_rank.to_dict(),
        ],
        "autofit_experiments": _summarize_autofit_experiments(
            af_res.experiment_records, af_res.experiments_dir
        ),
        "report_html": f"outputs/reports/{af_res.report_html_path.name}",
    }


def run_study2_simulated_9table_steering(
    agent_model: str,
    unsteered_iters: int,
    steered_iters: int,
) -> dict[str, Any]:
    print("\n=== STUDY 2: SIMULATED 9-Table Day-99 Survival (Steering + Offline Transpilation) ===", flush=True)
    bundle = build_cdisc_day99_multitable_cohort()
    folds = make_stratified_survival_folds(
        bundle.train_event, bundle.train_time, n_splits=5, random_state=42
    )
    enc = OutOfFoldSurvivalEncoder(method="deviance")
    y_oof = enc.fit_transform_oof(bundle.train_event, bundle.train_time, folds)

    classical_raw = evaluate_classical_survival_baselines(
        bundle, folds, y_oof, drop_protocol_counts=False
    )
    classical_clean = evaluate_classical_survival_baselines(
        bundle, folds, y_oof, drop_protocol_counts=True
    )
    tabpfn_single_table = evaluate_naive_vs_survfit_tabpfn4_ablations(
        bundle, folds, y_oof, drop_protocol_counts=False
    )
    for m in [*classical_raw, *classical_clean, *tabpfn_single_table]:
        print(
            f"  [Baseline ] {m.model_name}: CV={m.cv_cindex:.4f} | Test Stratified={m.test_stratified_cindex:.4f} "
            f"(Trial={m.test_trial_cindex:.4f}, Reg={m.test_registry_cindex:.4f})",
            flush=True,
        )

    # Session A: Unsteered Multi-Table Autofit (watches how unsteered CV rewards `n_*` visit counts!)
    slug_unsteered = "cdisc9_unsteered"
    print(f"\n  -> Launching LIVE Unsteered 9-Table Autofit ({unsteered_iters} iterations, model={agent_model})...", flush=True)
    af_unsteered = run_live_autofit_survival_session(
        bundle,
        folds,
        y_oof,
        session_root=SESSION_ROOT,
        run_slug=slug_unsteered,
        context=UNSTEERED_CONTEXT,
        max_iterations=unsteered_iters,
        agent_model=agent_model,
        effort="medium",
        use_portfolio=False,
    )
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    if af_unsteered.report_html_path.is_file():
        shutil.copy2(af_unsteered.report_html_path, REPORTS_DIR / af_unsteered.report_html_path.name)
    print(
        f"  [Unsteered] CV={af_unsteered.metrics_rank.cv_cindex:.4f} | Test Stratified={af_unsteered.metrics_rank.test_stratified_cindex:.4f} "
        f"(Trial={af_unsteered.metrics_rank.test_trial_cindex:.4f}, Reg={af_unsteered.metrics_rank.test_registry_cindex:.4f})",
        flush=True,
    )

    # Session B: Clinical Domain-Steered Multi-Table Autofit (quarantines `n_*` protocol leaks + builds Day 0->99 slopes + censoring reliability!)
    slug_steered = "cdisc9_clinical_steered"
    print(f"\n  -> Launching LIVE Clinical-Steered 9-Table Autofit ({steered_iters} iterations, model={agent_model})...", flush=True)
    protocol_drop = [
        "STUDYTYPE",
        *detect_protocol_schedule_columns(bundle.train_main),
    ]
    af_steered = run_live_autofit_survival_session(
        bundle,
        folds,
        y_oof,
        session_root=SESSION_ROOT,
        run_slug=slug_steered,
        context=CLINICAL_STEERED_CONTEXT,
        drop_columns=protocol_drop,
        max_iterations=steered_iters,
        agent_model=agent_model,
        effort="medium",
        use_portfolio=False,
    )
    if af_steered.report_html_path.is_file():
        shutil.copy2(af_steered.report_html_path, REPORTS_DIR / af_steered.report_html_path.name)
    print(
        f"  [Steered  ] CV={af_steered.metrics_rank.cv_cindex:.4f} | Test Stratified={af_steered.metrics_rank.test_stratified_cindex:.4f} "
        f"(Trial={af_steered.metrics_rank.test_trial_cindex:.4f}, Reg={af_steered.metrics_rank.test_registry_cindex:.4f})",
        flush=True,
    )

    # Transpile the steered session's feature pipeline into an offline bundle
    selected_exps = (
        list(af_steered.rank_summary["weights_rank"].keys())
        if af_steered.rank_summary
        else list(getattr(af_steered.autofit_model, "final_experiments_", []))
    )
    transpile_exps = selected_exps

    offline_bundle, m_transpiled, m_cox_only = compile_autofit_to_offline_bundle(
        af_steered.autofit_model,
        bundle,
        folds,
        y_oof,
        selected_experiments=transpile_exps,
        session_label=slug_steered,
    )
    print(
        f"  [Offline  ] {m_transpiled.model_name}: CV={m_transpiled.cv_cindex:.4f} | "
        f"Test Stratified={m_transpiled.test_stratified_cindex:.4f} (Trial={m_transpiled.test_trial_cindex:.4f}, Reg={m_transpiled.test_registry_cindex:.4f})",
        flush=True,
    )
    print(
        f"  [Cox only ] {m_cox_only.model_name}: CV={m_cox_only.cv_cindex:.4f} | "
        f"Test Stratified={m_cox_only.test_stratified_cindex:.4f}",
        flush=True,
    )

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    save_offline_bundle(offline_bundle, OUTPUTS_DIR / "offline_bundle.pkl")

    # Build and persist Day-99 Oncology Triage Engine + sample predictions/alerts for README & Web App
    cal = SurvivalCalibrationState.fit(
        offline_bundle.oof_ensemble_preds, bundle.train_event, bundle.train_time
    )
    triage_decisions = Day99TriageEngine(offline_bundle, cal).triage_dataframe(
        bundle.test_main.iloc[:30], bundle.test_tables
    )
    triage_engine = Day99TriageEngine(offline_bundle, cal, demo_patients=triage_decisions)
    with open(OUTPUTS_DIR / "triage_engine.pkl", "wb") as f:
        cloudpickle.dump(triage_engine, f)
    (OUTPUTS_DIR / "triage_demo_decisions.json").write_text(
        json.dumps(triage_decisions, indent=2)
    )

    # Save test risk arrays for Kaplan-Meier stratification plots
    np.savez_compressed(
        OUTPUTS_DIR / "cdisc9_predictions.npz",
        test_event=bundle.test_event,
        test_time=bundle.test_time,
        test_studytype=bundle.test_studytype,
        unsteered_test_risk=af_unsteered.test_rank_preds,
        steered_test_risk=af_steered.test_rank_preds,
        offline_test_risk=offline_bundle.predict_offline(bundle.test_main, bundle.test_tables),
    )

    # Copy key agent-written train.py scripts into outputs/autofit_scripts/ for clean Git inspection
    scripts_out = OUTPUTS_DIR / "autofit_scripts"
    scripts_out.mkdir(parents=True, exist_ok=True)
    for tag, af_run in (("unsteered", af_unsteered), ("steered", af_steered)):
        for p in sorted(af_run.experiments_dir.glob("*/train.py")):
            shutil.copy2(p, scripts_out / f"{tag}__{p.parent.name}.py")

    return {
        "cohort": {
            "name": bundle.name,
            "simulated": True,
            "n_train_registry": len(bundle.train_main),
            "n_test_total": len(bundle.test_main),
            "n_test_registry": int((bundle.test_studytype == 2).sum()),
            "n_test_trial": int((bundle.test_studytype == 1).sum()),
            "n_tables": 1 + len(bundle.train_tables),
            "train_event_rate": round(float(bundle.train_event.mean()), 4),
            "median_progress_day": round(float(np.median(bundle.train_time)), 1),
        },
        "models": [
            *[m.to_dict() for m in classical_raw],
            *[m.to_dict() for m in classical_clean],
            *[m.to_dict() for m in tabpfn_single_table],
            af_unsteered.metrics_linear.to_dict(),
            af_unsteered.metrics_rank.to_dict(),
            af_steered.metrics_linear.to_dict(),
            af_steered.metrics_rank.to_dict(),
            m_cox_only.to_dict(),
            m_transpiled.to_dict(),
        ],
        "unsteered_experiments": _summarize_autofit_experiments(
            af_unsteered.experiment_records, af_unsteered.experiments_dir
        ),
        "steered_experiments": _summarize_autofit_experiments(
            af_steered.experiment_records, af_steered.experiments_dir
        ),
        "rank_vs_linear_unsteered": {
            k: v
            for k, v in (af_unsteered.rank_summary or {}).items()
            if k != "oof_rank_blend"
        },
        "rank_vs_linear_steered": {
            k: v
            for k, v in (af_steered.rank_summary or {}).items()
            if k != "oof_rank_blend"
        },
        "triage_alerts_raised_in_sample30": sum(1 for d in triage_decisions if d["alert_raised"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SurvFit-PFN live TabPFN-4 + Autofit benchmarks")
    parser.add_argument("--agent-model", type=str, default="claude-opus-5-5")
    parser.add_argument("--rotterdam-iters", type=int, default=5)
    parser.add_argument("--unsteered-iters", type=int, default=5)
    parser.add_argument("--steered-iters", type=int, default=6)
    args = parser.parse_args()

    if not ensure_tabpfn_env():
        raise RuntimeError("TABPFN_TOKEN not found in environment or ~/.env")

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    s1_cache = OUTPUTS_DIR / "study1_cache.json"
    if s1_cache.is_file():
        print(f"Loading cached Study 1 results from {s1_cache}", flush=True)
        study1 = json.loads(s1_cache.read_text())
    else:
        study1 = run_study1_rotterdam_to_gbsg2(
            agent_model=args.agent_model,
            max_iterations=args.rotterdam_iters,
        )
        s1_cache.write_text(json.dumps(study1, indent=2))
    study2 = run_study2_simulated_9table_steering(
        agent_model=args.agent_model,
        unsteered_iters=args.unsteered_iters,
        steered_iters=args.steered_iters,
    )

    payload = {
        "agent_model": args.agent_model,
        "study1_rotterdam_to_gbsg2": study1,
        "study2_cdisc_9table": study2,
    }
    out_json = OUTPUTS_DIR / "benchmark_results.json"
    out_json.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved complete benchmark results -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
