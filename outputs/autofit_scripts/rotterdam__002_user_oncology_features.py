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


pipeline = Pipeline([
    ("features", OncologyFeatures()),
    ("model", get_model("tabpfn-regressor")),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target=['y_surv_risk', 'PROGRESS', 'PROGRESSDAY'],
    task="regression",
    metric="harrell_c_index",
    custom_metric_path=".autofit_sessions/rotterdam_gbsg2_clinical/custom_metric.py",
    experiment_name="user_oncology_features",
    description="User asked for oncology transforms: log1p(pos_nodes), St. Gallen nodal tiers (0,1-3,4-9,>=10), log PgR-ER balance, PgR/(ER+10), double-negative ER/PgR flag, NPI proxy; drop regimen_code if present (absent in train.csv).",
    based_on="baseline",
    single_fold=False,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
