"""Oncology prognostic features requested by the user."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from autofit.core import evaluate, get_model


class OncologyFeatures(BaseEstimator, TransformerMixin):
    """Stateless per-row prognostic transforms; drops registry coding if present."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X = X.drop(columns=["regimen_code"], errors="ignore")
        nodes = pd.to_numeric(X.get("pos_nodes"), errors="coerce").astype(float)
        pgr = pd.to_numeric(X.get("pgr_fmol"), errors="coerce").astype(float)
        er = pd.to_numeric(X.get("er_fmol"), errors="coerce").astype(float)
        size = pd.to_numeric(X.get("tumor_size_mm_est"), errors="coerce").astype(float)
        grade = pd.to_numeric(X.get("tumor_grade"), errors="coerce").astype(float)

        X["log_nodes"] = np.log1p(nodes.clip(lower=0))
        tier = np.select([nodes <= 0, nodes <= 3, nodes <= 9, nodes >= 10], [0, 1, 2, 3], default=np.nan)
        X["nodal_tier"] = np.where(nodes.isna(), np.nan, tier)
        X["hr_log_balance"] = np.log1p(pgr.clip(lower=0)) - np.log1p(er.clip(lower=0))
        X["pgr_er_ratio"] = pgr / (er + 10.0)
        dn = ((er < 10) & (pgr < 10)).astype(float)
        X["double_negative"] = np.where(er.isna() | pgr.isna(), np.nan, dn)
        X["npi_proxy"] = 0.02 * size + grade + np.minimum(nodes, 4)
        return X


class CensorTrust(BaseEstimator, TransformerMixin):
    """label_reliability from the training label: events full trust, censored rows by exposure."""

    def fit(self, X, y=None):
        return self

    def _y1d(self, y):
        arr = np.asarray(y, dtype=np.float64)
        return arr[:, 0] if arr.ndim == 2 else arr.reshape(-1)

    def fit_transform(self, X, y=None):
        if y is None:
            return self.transform(X)
        y = self._y1d(y)
        is_ev = (np.abs(np.round(y * 1e5).astype(np.int64)) % 2) == 1
        trust = np.where(is_ev, 1.0, np.clip(1.0 - np.exp(-0.5 * np.square(np.minimum(y, 0.0))), 0.12, 1.0))
        return X.assign(trust=trust)

    def transform(self, X):
        return X.assign(trust=1.0)


pipeline = Pipeline([
    ("features", OncologyFeatures()),
    ("trust", CensorTrust()),
    ("model", get_model(
        "tabpfn-regressor",
        label_reliability_column="trust",
        inference_config={
            "REGRESSION_TARGET_SIGN_FLIP": False,
            "PREPROCESS_TRANSFORMS": [
                {"name": name, "categorical_name": cat,
                 "append_original": False, "differentiable": False,
                 "global_transformer_name": None, "max_features_per_estimator": 2048,
                 "max_onehot_cardinality": None, "random_sign_flip_numericals": False}
                for name, cat in [
                    ("none", "ordinal"),
                    ("safepower", "ordinal_shuffled"),
                    ("squashing_scaler_default", "ordinal_shuffled"),
                    ("quantile_norm", "ordinal"),
                ]
            ],
        },
    )),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target=['y_surv_risk', 'PROGRESS', 'PROGRESSDAY'],
    task="regression",
    metric="harrell_c_index",
    custom_metric_path=".autofit_sessions/rotterdam_gbsg2_clinical/custom_metric.py",
    experiment_name="no_target_sign_flip",
    description="004 with REGRESSION_TARGET_SIGN_FLIP=False: the signed risk target encodes event vs censoring, so a mirrored target is unlike the real one.",
    based_on="004_no_sign_flip",
    single_fold=False,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
