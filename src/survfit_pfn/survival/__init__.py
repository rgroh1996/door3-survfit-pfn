"""Survival modeling, fold-locked hazard targets, and Autofit runtime fixes."""

from survfit_pfn.survival.autofit_fixes import (
    EmpiricalCDFRankBlender,
    apply_autofit_runtime_patches,
    fixed_lookup_tables,
    fixed_predict_csv,
    fixed_score_csv,
    rank_greedy_ensemble,
)
from survfit_pfn.survival.harness import (
    CLINICAL_STEERED_CONTEXT,
    METRIC_FILE_PATH,
    UNSTEERED_CONTEXT,
    AutofitSurvivalRunResult,
    EvaluationMetrics,
    ensure_tabpfn_env,
    evaluate_classical_survival_baselines,
    evaluate_naive_vs_survfit_tabpfn4_ablations,
    run_live_autofit_survival_session,
    score_predictions_on_bundle,
)
from survfit_pfn.survival.targets import (
    CensoringReliabilityTransformer,
    OutOfFoldSurvivalEncoder,
    decode_event_and_reliability_from_deviance,
    make_stratified_survival_folds,
)

__all__ = [
    "CLINICAL_STEERED_CONTEXT",
    "METRIC_FILE_PATH",
    "UNSTEERED_CONTEXT",
    "AutofitSurvivalRunResult",
    "CensoringReliabilityTransformer",
    "EmpiricalCDFRankBlender",
    "EvaluationMetrics",
    "OutOfFoldSurvivalEncoder",
    "apply_autofit_runtime_patches",
    "decode_event_and_reliability_from_deviance",
    "evaluate_classical_survival_baselines",
    "evaluate_naive_vs_survfit_tabpfn4_ablations",
    "fixed_lookup_tables",
    "fixed_predict_csv",
    "fixed_score_csv",
    "make_stratified_survival_folds",
    "rank_greedy_ensemble",
    "run_live_autofit_survival_session",
    "score_predictions_on_bundle",
]
