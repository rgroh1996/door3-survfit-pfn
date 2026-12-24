"""autofit-codecomp: export Autofit feature pipelines to an offline (Internet-OFF) survival bundle.

Kaggle Code Competitions disable internet while scoring, so a cloud `TabPFN-4` pipeline cannot run there.
This module:
1. Extracts the feature steps (`pipeline[:-1]`) from an Autofit session and discards the TabPFN estimator.
2. Fits a 5-head open-source survival ensemble on the true `(PROGRESS, PROGRESSDAY)` labels.
   No TabPFN output is used for training, in view of Prior Labs GTC section 10.1.1 (knowledge distillation).
3. Emits an `.ipynb` that makes no network calls.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cloudpickle
import lightgbm as lgb
import nbformat
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from autofit.core.autofit import Autofit, _align_to_fit_dtypes, _object_columns
from autofit.core.data import canonical_frame
from autofit.core.evaluate import transform_steps
from survfit_pfn.data.oncology_cohorts import SurvivalCohortBundle
from survfit_pfn.survival.harness import EvaluationMetrics, score_predictions_on_bundle
from survfit_pfn.survival.targets import (
    OutOfFoldSurvivalEncoder,
    decode_event_and_reliability_from_deviance,
)


def extract_session_feature_transformers(
    af: Autofit,
    selected_experiments: list[str] | None = None,
) -> dict[str, Pipeline]:
    """Load `pipeline[:-1]` (pure CPU feature transformers) for selected Autofit experiments."""
    exp_dir = Path(af.session_dir_)
    names = selected_experiments or list(getattr(af, "final_experiments_", []) or [])
    if not names:
        names = [p.parent.name for p in sorted(exp_dir.glob("*/pipeline.pkl"))[:1]]

    extracted: dict[str, Pipeline] = {}
    for name in names:
        pkl_path = exp_dir / name / "pipeline.pkl"
        if not pkl_path.is_file():
            continue
        with open(pkl_path, "rb") as f:
            full_pipe: Pipeline = cloudpickle.load(f)
        # Strip final TabPFN cloud model AND any trailing label_reliability helper step
        steps = [
            (sname, step)
            for sname, step in full_pipe.steps[:-1]
            if step.__class__.__name__ != "CensoringReliabilityTransformer"
            and "trust" not in sname.lower()
            and "reliability" not in sname.lower()
        ]
        extracted[name] = Pipeline(steps) if steps else Pipeline([("identity", "passthrough")])
    return extracted


def _apply_feature_pipelines(
    af: Autofit,
    feature_pipes: dict[str, Pipeline],
    X_main: pd.DataFrame,
    extra_tables: dict[str, pd.DataFrame],
    y_train: pd.Series | None = None,
    *,
    fit: bool,
) -> tuple[pd.DataFrame, dict[str, Pipeline]]:
    """Fit or transform all extracted Autofit feature pipelines and concatenate unique columns."""
    fit_cols = list(af._fit_dtypes_.keys())
    X_clean = X_main.reindex(
        columns=[c for c in fit_cols if c in X_main.columns]
        + [c for c in fit_cols if c not in X_main.columns],
        fill_value=np.nan,
    )
    X_canon = _align_to_fit_dtypes(
        canonical_frame(X_clean, str_cols=_object_columns(af._fit_dtypes_)),
        af._fit_dtypes_,
        af._fit_allnull_columns_,
    )
    extra_canon = {}
    for tname, tbl in (extra_tables or {}).items():
        ref_dt = getattr(af, "_extra_fit_dtypes_", {}).get(tname, dict(tbl.dtypes))
        ref_null = getattr(af, "_extra_fit_allnull_", {}).get(tname, [])
        extra_canon[tname] = _align_to_fit_dtypes(
            canonical_frame(tbl, str_cols=_object_columns(ref_dt)),
            ref_dt,
            ref_null,
        )

    frames: list[pd.DataFrame] = []
    fitted_out: dict[str, Pipeline] = {}
    seen_cols: set[str] = set()

    for idx, (exp_name, fpipe) in enumerate(feature_pipes.items()):
        work_pipe = clone(fpipe) if fit else fpipe
        af._update_pipeline_tables(work_pipe, extra_canon)
        if work_pipe.steps == [("identity", "passthrough")]:
            feat_df = X_canon.copy()
        elif fit:
            work_pipe.fit(X_canon, y_train)
            feat_df = pd.DataFrame(transform_steps(work_pipe, X_canon))
        else:
            feat_df = pd.DataFrame(transform_steps(work_pipe, X_canon))
        fitted_out[exp_name] = work_pipe

        feat_df = feat_df.reset_index(drop=True)
        drop_meta = [
            c
            for c in feat_df.columns
            if str(c) in ("USUBJID", "__surv_trust__", "trust", "fold")
        ]
        if drop_meta:
            feat_df = feat_df.drop(columns=drop_meta, errors="ignore")

        new_cols = {}
        for col in feat_df.columns:
            cname = str(col)
            if idx == 0 and cname not in seen_cols:
                seen_cols.add(cname)
                new_cols[cname] = feat_df[col]
            elif f"{exp_name}__{cname}" not in seen_cols and cname not in seen_cols:
                seen_cols.add(cname)
                new_cols[cname] = feat_df[col]
            elif idx > 0:
                ns = f"e{idx}_{cname}"
                if ns not in seen_cols:
                    seen_cols.add(ns)
                    new_cols[ns] = feat_df[col]
        if new_cols:
            frames.append(pd.DataFrame(new_cols))

    merged = (
        pd.concat(frames, axis=1)
        if frames
        else X_canon.drop(columns=["USUBJID"], errors="ignore")
    )
    merged = merged.replace([np.inf, -np.inf], np.nan)
    return merged, fitted_out


def _ecdf_from_ref(ref_1d: np.ndarray, query_1d: np.ndarray) -> np.ndarray:
    """Row-independent empirical CDF mapping `query_1d` against sorted OOF `ref_1d`."""
    s = np.sort(np.asarray(ref_1d, dtype=np.float64).reshape(-1))
    q = np.asarray(query_1d, dtype=np.float64).reshape(-1)
    mid = 0.5 * (np.searchsorted(s, q, side="left") + np.searchsorted(s, q, side="right"))
    return (mid + 0.5) / (len(s) + 1.0)


@dataclass
class OfflineTranspiledBundle:
    """Offline survival bundle trained only on ground-truth labels (no TabPFN outputs)."""

    session_label: str
    selected_experiments: list[str]
    autofit_stub: Autofit  # Holds dtype metadata & table update logic only (zero API calls / outputs)
    fitted_feature_pipes: dict[str, Pipeline]
    preprocessor: ColumnTransformer
    enet_dev_models: list[ElasticNet]
    enet_rmst_models: list[ElasticNet]
    xgb_aft_models: list[xgb.Booster]
    xgb_cox_models: list[xgb.Booster]
    lgb_dev_models: list[lgb.LGBMRegressor]
    oof_head_refs: list[np.ndarray]
    head_weights: tuple[float, float, float, float, float] = (0.30, 0.18, 0.20, 0.14, 0.18)
    oof_ensemble_preds: np.ndarray | None = None
    oof_cox_only_preds: np.ndarray | None = None

    def predict_offline(
        self,
        X_main: pd.DataFrame,
        extra_tables: dict[str, pd.DataFrame] | None = None,
    ) -> np.ndarray:
        """Predict relative progression risk scores completely offline (1-row or batch invariant)."""
        feat_df, _ = _apply_feature_pipelines(
            self.autofit_stub,
            self.fitted_feature_pipes,
            X_main,
            extra_tables or {},
            fit=False,
        )
        Xt = np.clip(self.preprocessor.transform(feat_df), -6.0, 6.0)
        dte = xgb.DMatrix(Xt)

        raw_heads = [
            np.mean([m.predict(Xt) for m in self.enet_dev_models], axis=0),
            np.mean([m.predict(Xt) for m in self.enet_rmst_models], axis=0),
            np.mean([-m.predict(dte, output_margin=True) for m in self.xgb_aft_models], axis=0),
            np.mean([m.predict(dte, output_margin=True) for m in self.xgb_cox_models], axis=0),
            np.mean([m.predict(Xt) for m in self.lgb_dev_models], axis=0),
        ]
        acc = np.zeros(len(X_main), dtype=np.float64)
        for w, ref, pred in zip(self.head_weights, self.oof_head_refs, raw_heads):
            acc += w * _ecdf_from_ref(ref, pred)
        return acc


def compile_autofit_to_offline_bundle(
    af: Autofit,
    bundle: SurvivalCohortBundle,
    folds: np.ndarray,
    y_oof_df: pd.DataFrame,
    *,
    selected_experiments: list[str] | None = None,
    session_label: str = "survfit_steered",
) -> tuple[OfflineTranspiledBundle, EvaluationMetrics, EvaluationMetrics]:
    """Transpile an Autofit session's `pipeline[:-1]` features into a pure survival bundle (zero TabPFN-4 outputs).

    `TabPFN-4` API outputs are never used to train these models. All 5 offline heads fit directly onto ground-truth `(PROGRESS, PROGRESSDAY)`.

    Returns:
        `(offline_bundle, metrics_survfit_multihead_bundle, metrics_single_cox_on_autofit_features)`
    """
    t0 = time.perf_counter()
    raw_pipes = extract_session_feature_transformers(af, selected_experiments)

    stub = Autofit(task="regression", use_ensemble=False, table_keys=bundle.table_keys or None)
    stub._fit_dtypes_ = dict(af._fit_dtypes_)
    stub._fit_allnull_columns_ = list(af._fit_allnull_columns_)
    stub._extra_fit_dtypes_ = dict(getattr(af, "_extra_fit_dtypes_", {}))
    stub._extra_fit_allnull_ = dict(getattr(af, "_extra_fit_allnull_", {}))

    y_dev = y_oof_df["y_surv_risk"].to_numpy(dtype=np.float64)
    _, row_trust = decode_event_and_reliability_from_deviance(y_dev)
    y_rmst = (
        OutOfFoldSurvivalEncoder(method="rmst_pseudo")
        .fit_transform_oof(bundle.train_event, bundle.train_time, folds)["y_surv_risk"]
        .to_numpy(dtype=np.float64)
    )
    y_low = bundle.train_time.astype(np.float64)
    y_high = np.where(bundle.train_event == 1, bundle.train_time.astype(np.float64), np.inf)
    y_cox_signed = np.where(bundle.train_event == 1, bundle.train_time, -bundle.train_time)

    uniq_folds = sorted(int(f) for f in np.unique(folds) if f >= 0)
    n_tr = len(bundle.train_main)
    n_te = len(bundle.test_main)
    weights = (0.30, 0.18, 0.20, 0.14, 0.18)

    oof_heads = [np.zeros(n_tr, dtype=np.float64) for _ in range(5)]
    te_folds = np.zeros((len(uniq_folds), n_te), dtype=np.float64)
    te_cox_only_folds = np.zeros((len(uniq_folds), n_te), dtype=np.float64)

    full_feat_tr, full_fitted_pipes = _apply_feature_pipelines(
        stub, raw_pipes, bundle.train_main, bundle.train_tables, y_oof_df.iloc[:, 0], fit=True
    )
    num_cols = list(full_feat_tr.select_dtypes(include=["number"]).columns)
    cat_cols = [c for c in full_feat_tr.columns if c not in num_cols]

    def _make_pre(n_c: list[str], c_c: list[str]) -> ColumnTransformer:
        steps = []
        if n_c:
            steps.append(
                ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", RobustScaler())]), n_c)
            )
        if c_c:
            steps.append(
                (
                    "cat",
                    Pipeline(
                        [
                            ("imp", SimpleImputer(strategy="most_frequent")),
                            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                        ]
                    ),
                    c_c,
                )
            )
        return ColumnTransformer(transformers=steps)

    full_pre = _make_pre(num_cols, cat_cols)
    Xt_full_all = np.clip(full_pre.fit_transform(full_feat_tr), -6.0, 6.0)

    enet_dev_models: list[ElasticNet] = []
    enet_rmst_models: list[ElasticNet] = []
    xgb_aft_models: list[xgb.Booster] = []
    xgb_cox_models: list[xgb.Booster] = []
    lgb_dev_models: list[lgb.LGBMRegressor] = []

    for k_idx, f_val in enumerate(uniq_folds):
        val_m = folds == f_val
        tr_m = ~val_m

        tr_sub_tables = {
            tn: df[df[bundle.id_col].isin(set(bundle.train_main.iloc[tr_m][bundle.id_col]))]
            for tn, df in bundle.train_tables.items()
        }
        va_sub_tables = {
            tn: df[df[bundle.id_col].isin(set(bundle.train_main.iloc[val_m][bundle.id_col]))]
            for tn, df in bundle.train_tables.items()
        }

        feat_tr_f, fold_pipes = _apply_feature_pipelines(
            stub,
            raw_pipes,
            bundle.train_main.iloc[tr_m].reset_index(drop=True),
            tr_sub_tables,
            y_oof_df.iloc[tr_m, 0].reset_index(drop=True),
            fit=True,
        )
        feat_va_f, _ = _apply_feature_pipelines(
            stub,
            fold_pipes,
            bundle.train_main.iloc[val_m].reset_index(drop=True),
            va_sub_tables,
            fit=False,
        )
        feat_te_f, _ = _apply_feature_pipelines(
            stub,
            fold_pipes,
            bundle.test_main,
            bundle.test_tables,
            fit=False,
        )
        feat_va_f = feat_va_f.reindex(columns=feat_tr_f.columns, fill_value=np.nan)
        feat_te_f = feat_te_f.reindex(columns=feat_tr_f.columns, fill_value=np.nan)

        f_num = list(feat_tr_f.select_dtypes(include=["number"]).columns)
        f_cat = [c for c in feat_tr_f.columns if c not in f_num]
        f_pre = _make_pre(f_num, f_cat)
        Xt_tr = np.clip(f_pre.fit_transform(feat_tr_f), -6.0, 6.0)
        Xt_va = np.clip(f_pre.transform(feat_va_f), -6.0, 6.0)
        Xt_te = np.clip(f_pre.transform(feat_te_f), -6.0, 6.0)

        # 5 Pure Survival Heads trained exclusively on ground-truth `(PROGRESS, PROGRESSDAY)`
        m_en_dev = ElasticNet(
            alpha=0.05, l1_ratio=0.25, max_iter=3000, random_state=100 + f_val
        ).fit(Xt_tr, y_dev[tr_m], sample_weight=row_trust[tr_m])
        m_en_rmst = ElasticNet(
            alpha=0.06, l1_ratio=0.20, max_iter=3000, random_state=150 + f_val
        ).fit(Xt_tr, y_rmst[tr_m], sample_weight=row_trust[tr_m])

        dtr_aft = xgb.DMatrix(Xt_tr)
        dtr_aft.set_float_info("label_lower_bound", y_low[tr_m])
        dtr_aft.set_float_info("label_upper_bound", y_high[tr_m])
        m_xaft = xgb.train(
            {
                "objective": "survival:aft",
                "eval_metric": "aft-nloglik",
                "aft_loss_distribution": "logistic",
                "aft_loss_distribution_scale": 1.2,
                "max_depth": 3,
                "eta": 0.03,
                "subsample": 0.8,
                "colsample_bytree": 0.75,
                "min_child_weight": 15,
                "reg_alpha": 1.5,
                "reg_lambda": 5.0,
                "seed": 200 + f_val,
                "verbosity": 0,
            },
            dtr_aft,
            num_boost_round=220,
        )
        m_xcox = xgb.train(
            {
                "objective": "survival:cox",
                "eval_metric": "cox-nloglik",
                "max_depth": 3,
                "eta": 0.03,
                "subsample": 0.8,
                "colsample_bytree": 0.75,
                "min_child_weight": 15,
                "reg_alpha": 1.5,
                "reg_lambda": 5.0,
                "seed": 300 + f_val,
                "verbosity": 0,
            },
            xgb.DMatrix(Xt_tr, label=y_cox_signed[tr_m]),
            num_boost_round=180,
        )
        m_lgb = lgb.LGBMRegressor(
            n_estimators=200,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=18,
            subsample=0.8,
            colsample_bytree=0.75,
            reg_lambda=4.0,
            random_state=350 + f_val,
            verbose=-1,
        ).fit(Xt_tr, y_dev[tr_m], sample_weight=row_trust[tr_m])

        dva, dte = xgb.DMatrix(Xt_va), xgb.DMatrix(Xt_te)
        va_list = [
            m_en_dev.predict(Xt_va),
            m_en_rmst.predict(Xt_va),
            -m_xaft.predict(dva, output_margin=True),
            m_xcox.predict(dva, output_margin=True),
            m_lgb.predict(Xt_va),
        ]
        te_list = [
            m_en_dev.predict(Xt_te),
            m_en_rmst.predict(Xt_te),
            -m_xaft.predict(dte, output_margin=True),
            m_xcox.predict(dte, output_margin=True),
            m_lgb.predict(Xt_te),
        ]
        for h_i in range(5):
            oof_heads[h_i][val_m] = va_list[h_i]
        te_folds[k_idx] = sum(
            w * _ecdf_from_ref(vp, tp) for w, vp, tp in zip(weights, va_list, te_list)
        )
        te_cox_only_folds[k_idx] = _ecdf_from_ref(va_list[3], te_list[3])

        # Portable full-schema models for standalone `.pkl` serving (e.g. `survfit-triage`)
        enet_dev_models.append(
            ElasticNet(alpha=0.05, l1_ratio=0.25, max_iter=3000, random_state=400 + f_val).fit(
                Xt_full_all[tr_m], y_dev[tr_m], sample_weight=row_trust[tr_m]
            )
        )
        enet_rmst_models.append(
            ElasticNet(alpha=0.06, l1_ratio=0.20, max_iter=3000, random_state=450 + f_val).fit(
                Xt_full_all[tr_m], y_rmst[tr_m], sample_weight=row_trust[tr_m]
            )
        )
        d_full_aft = xgb.DMatrix(Xt_full_all[tr_m])
        d_full_aft.set_float_info("label_lower_bound", y_low[tr_m])
        d_full_aft.set_float_info("label_upper_bound", y_high[tr_m])
        xgb_aft_models.append(
            xgb.train(
                {
                    "objective": "survival:aft",
                    "eval_metric": "aft-nloglik",
                    "aft_loss_distribution": "logistic",
                    "aft_loss_distribution_scale": 1.2,
                    "max_depth": 3,
                    "eta": 0.03,
                    "subsample": 0.8,
                    "colsample_bytree": 0.75,
                    "min_child_weight": 15,
                    "reg_alpha": 1.5,
                    "reg_lambda": 5.0,
                    "seed": 500 + f_val,
                    "verbosity": 0,
                },
                d_full_aft,
                num_boost_round=220,
            )
        )
        xgb_cox_models.append(
            xgb.train(
                {
                    "objective": "survival:cox",
                    "eval_metric": "cox-nloglik",
                    "max_depth": 3,
                    "eta": 0.03,
                    "subsample": 0.8,
                    "colsample_bytree": 0.75,
                    "min_child_weight": 15,
                    "reg_alpha": 1.5,
                    "reg_lambda": 5.0,
                    "seed": 600 + f_val,
                    "verbosity": 0,
                },
                xgb.DMatrix(Xt_full_all[tr_m], label=y_cox_signed[tr_m]),
                num_boost_round=180,
            )
        )
        lgb_dev_models.append(
            lgb.LGBMRegressor(
                n_estimators=200,
                learning_rate=0.03,
                num_leaves=15,
                min_child_samples=18,
                subsample=0.8,
                colsample_bytree=0.75,
                reg_lambda=4.0,
                random_state=650 + f_val,
                verbose=-1,
            ).fit(Xt_full_all[tr_m], y_dev[tr_m], sample_weight=row_trust[tr_m])
        )

    oof_blend = sum(w * _ecdf_from_ref(h, h) for w, h in zip(weights, oof_heads))
    oof_cox_only = oof_heads[3]
    wall_s = time.perf_counter() - t0

    offline_bundle = OfflineTranspiledBundle(
        session_label=session_label,
        selected_experiments=list(raw_pipes.keys()),
        autofit_stub=stub,
        fitted_feature_pipes=full_fitted_pipes,
        preprocessor=full_pre,
        enet_dev_models=enet_dev_models,
        enet_rmst_models=enet_rmst_models,
        xgb_aft_models=xgb_aft_models,
        xgb_cox_models=xgb_cox_models,
        lgb_dev_models=lgb_dev_models,
        oof_head_refs=oof_heads,
        head_weights=weights,
        oof_ensemble_preds=oof_blend,
        oof_cox_only_preds=oof_cox_only,
    )

    metrics_cox_only = score_predictions_on_bundle(
        "Single-Head XGBoost Cox on Autofit Features (No Deviance/Trust Multi-Head)",
        bundle,
        oof_cox_only,
        te_cox_only_folds.mean(axis=0),
        wall_s,
    )
    metrics_transpiled = score_predictions_on_bundle(
        "autofit-codecomp Offline Bundle (Pipeline Transpilation)",
        bundle,
        oof_blend,
        te_folds.mean(axis=0),
        wall_s,
        extra={"selected_experiments": list(raw_pipes.keys()), "trained_on_tabpfn_outputs": False},
    )
    return offline_bundle, metrics_transpiled, metrics_cox_only


def save_offline_bundle(bundle: OfflineTranspiledBundle, output_pkl: str | Path) -> Path:
    """Serialize `OfflineTranspiledBundle` via cloudpickle for offline Kaggle or Triage serving."""
    out = Path(output_pkl)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        cloudpickle.dump(bundle, f)
    return out


def compile_kaggle_codecomp_notebook(
    *,
    session_dir: Path,
    selected_experiments: list[str],
    output_notebook_path: Path,
    offline_bundle_pkl: Path | None = None,
    competition_slug: str = "novartis-breastcancer",
    metrics_summary: dict[str, Any] | None = None,
    cohort_note: str = "",
) -> Path:
    """Compile a forkable offline Kaggle notebook (`.ipynb`)."""
    nb = nbformat.v4.new_notebook()
    cells = []

    script_snippets: list[str] = []
    for exp_name in selected_experiments:
        train_py = session_dir / exp_name / "train.py"
        if train_py.is_file():
            script_snippets.append(f"# === {exp_name}/train.py ===\n" + train_py.read_text())

    joined_scripts = "\n\n".join(script_snippets) if script_snippets else "# Baseline Autofit session"
    summary_json = json.dumps(metrics_summary or {}, indent=2)

    cells.append(
        nbformat.v4.new_markdown_cell(
            f"# SurvFit-PFN -> Offline Kaggle Code-Competition Submission (`{competition_slug}`)\n\n"
            f"{cohort_note}"
            "Generated by **`autofit-codecomp`**: Autofit feature steps (`pipeline[:-1]`) plus open-source survival "
            "models trained on the true labels. No `TabPFN-4` outputs are used for training.\n\n"
            "- **Internet Requirement:** `OFF`\n"
            "- **Evaluation Metric:** Stratified Harrell's Concordance Index (`0.5 * C_trial + 0.5 * C_registry`)\n"
            f"- **Selected Autofit Feature Pipelines:** `{selected_experiments}`\n\n"
            "### Local Locked-CV & Holdout Benchmark Summary\n"
            f"```json\n{summary_json}\n```"
        )
    )

    cells.append(
        nbformat.v4.new_markdown_cell(
            "## 1. Agent-Discovered Multi-Table Feature Scripts (Audit Trail)\n"
            "Below are the exact leak-free `ExtraTablesTransformer` pipelines discovered locally by Autofit:"
        )
    )

    cells.append(
        nbformat.v4.new_code_cell(
            f"AUTOFIT_DISCOVERED_SCRIPTS = {joined_scripts!r}\n"
            "print(f'Embedded {len(AUTOFIT_DISCOVERED_SCRIPTS):,} chars of Autofit pipeline code.')"
        )
    )

    bundle_path_literal = repr(f"outputs/{offline_bundle_pkl.name}") if offline_bundle_pkl else "None"

    cells.append(
        nbformat.v4.new_code_cell(
            "from pathlib import Path\n"
            "import cloudpickle\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "import lightgbm as lgb\n"
            "import xgboost as xgb\n\n"
            f"COMP_DIR = Path('/kaggle/input/{competition_slug}')\n"
            "LOCAL_NOVARTIS = Path('data/raw/novartis')\n"
            f"ATTACHED_BUNDLE = Path('/kaggle/input/survfit-pfn-offline/offline_bundle.pkl')\n"
            f"LOCAL_BUNDLE = Path({bundle_path_literal}) if {bundle_path_literal} != 'None' else None\n\n"
            "EXTRA_TABLES = ('ECOG', 'VS', 'ECG', 'QS1', 'QS2', 'PriorMED', 'PriorRAD', 'PriorSUR')\n"
            "READ_KW = {'low_memory': False, 'float_precision': 'round_trip'}\n\n"
            "def read_preserving_strings(path: Path, ref_df: pd.DataFrame) -> pd.DataFrame:\n"
            "    obj_cols = [c for c, dt in ref_df.dtypes.items() if dt == np.dtype('O')]\n"
            "    hdr = pd.read_csv(path, nrows=0, **READ_KW).columns\n"
            "    pin = {c: str for c in hdr if c in set(obj_cols) | {'USUBJID'}}\n"
            "    return pd.read_csv(path, dtype=pin or None, **READ_KW)\n"
        )
    )

    cells.append(
        nbformat.v4.new_code_cell(
            "bundle_file = ATTACHED_BUNDLE if ATTACHED_BUNDLE.is_file() else (LOCAL_BUNDLE if LOCAL_BUNDLE and LOCAL_BUNDLE.is_file() else None)\n"
            "data_root = COMP_DIR if (COMP_DIR / 'test.csv').is_file() else (LOCAL_NOVARTIS if (LOCAL_NOVARTIS / 'test.csv').is_file() else None)\n\n"
            "if data_root is not None:\n"
            "    train_df = pd.read_csv(data_root / 'train.csv', dtype={'USUBJID': str}, **READ_KW)\n"
            "    X_tr = train_df.drop(columns=[c for c in ('PROGRESS', 'PROGRESSDAY') if c in train_df.columns])\n"
            "    test_df = read_preserving_strings(data_root / 'test.csv', X_tr)\n"
            "    test_tables = {}\n"
            "    for name in EXTRA_TABLES:\n"
            "        tr_p, te_p = data_root / 'train' / f'{name}.csv', data_root / 'test' / f'{name}.csv'\n"
            "        if tr_p.is_file() and te_p.is_file():\n"
            "            ref_t = pd.read_csv(tr_p, dtype={'USUBJID': str}, **READ_KW)\n"
            "            test_tables[name] = read_preserving_strings(te_p, ref_t)\n"
            "    if bundle_file is not None:\n"
            "        with open(bundle_file, 'rb') as f:\n"
            "            transpiled = cloudpickle.load(f)\n"
            "        preds = transpiled.predict_offline(test_df, test_tables)\n"
            "    else:\n"
            "        ev = train_df['PROGRESS'].to_numpy(dtype=int)\n"
            "        tm = train_df['PROGRESSDAY'].to_numpy(dtype=float)\n"
            "        drop_c = [c for c in X_tr.columns if c in ('USUBJID', 'STUDYTYPE') or str(c).startswith('n_')]\n"
            "        num_c = [c for c in X_tr.drop(columns=drop_c).select_dtypes(include=['number']).columns]\n"
            "        dtr = xgb.DMatrix(X_tr[num_c].to_numpy(), label=np.where(ev == 1, tm, -tm))\n"
            "        bst = xgb.train({'objective': 'survival:cox', 'max_depth': 3, 'eta': 0.03, 'reg_lambda': 3.0, 'seed': 42}, dtr, num_boost_round=200)\n"
            "        preds = bst.predict(xgb.DMatrix(test_df[num_c].to_numpy()), output_margin=True)\n"
            "    sub = pd.DataFrame({'USUBJID': test_df['USUBJID'].astype(str), 'prediction': np.asarray(preds, dtype=float)})\n"
            "else:\n"
            "    from survfit_pfn.data import build_cdisc_day99_multitable_cohort\n"
            "    demo = build_cdisc_day99_multitable_cohort()\n"
            "    with open(bundle_file, 'rb') as f:\n"
            "        transpiled = cloudpickle.load(f)\n"
            "    preds = transpiled.predict_offline(demo.test_main, demo.test_tables)\n"
            "    sub = pd.DataFrame({'USUBJID': demo.test_main['USUBJID'].astype(str), 'prediction': np.asarray(preds, dtype=float)})\n\n"
            "assert len(sub) > 0 and list(sub.columns) == ['USUBJID', 'prediction']\n"
            "assert np.isfinite(sub['prediction']).all() and sub['USUBJID'].isna().sum() == 0\n"
            "out_csv = Path('submission.csv')\n"
            "sub.to_csv(out_csv, index=False)\n"
            "print(f'Wrote verified offline Kaggle submission: {out_csv} ({len(sub):,} patients)')\n"
            "sub.head(10)"
        )
    )

    nb["cells"] = cells
    output_notebook_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_notebook_path, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)
    return output_notebook_path


def main() -> None:
    """CLI entrypoint: `autofit-codecomp --session-dir ...`."""
    parser = argparse.ArgumentParser(
        description="Transpile an Autofit survival session's feature pipelines into an offline Kaggle notebook."
    )
    parser.add_argument("--session-dir", type=Path, required=True, help="Autofit session experiments directory")
    parser.add_argument("--bundle-pkl", type=Path, default=None, help="Path to saved OfflineTranspiledBundle .pkl")
    parser.add_argument(
        "--out-notebook",
        type=Path,
        default=Path("outputs/offline_submission.ipynb"),
        help="Destination Kaggle submission .ipynb",
    )
    parser.add_argument(
        "--experiments",
        nargs="*",
        default=None,
        help="Selected experiment directories (defaults to all succeeded experiments)",
    )
    args = parser.parse_args()
    exps = args.experiments or [
        p.parent.name for p in sorted(args.session_dir.glob("*/result.json"))
    ]
    out = compile_kaggle_codecomp_notebook(
        session_dir=args.session_dir,
        selected_experiments=exps,
        output_notebook_path=args.out_notebook,
        offline_bundle_pkl=args.bundle_pkl,
    )
    print(f"Compiled offline Kaggle Code-Competition notebook -> {out}")


if __name__ == "__main__":
    main()
