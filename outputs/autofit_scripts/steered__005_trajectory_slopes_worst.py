"""Day-0 -> Day-99 trajectory features (user steering)."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from autofit.core import ExtraTablesTransformer, evaluate, get_model, load_table

# Load extra tables
ECOG = load_table(".autofit_sessions/cdisc9_clinical_steered/data/ECOG.csv")
VS = load_table(".autofit_sessions/cdisc9_clinical_steered/data/VS.csv")
ECG = load_table(".autofit_sessions/cdisc9_clinical_steered/data/ECG.csv")
QS1 = load_table(".autofit_sessions/cdisc9_clinical_steered/data/QS1.csv")
QS2 = load_table(".autofit_sessions/cdisc9_clinical_steered/data/QS2.csv")
PriorMED = load_table(".autofit_sessions/cdisc9_clinical_steered/data/PriorMED.csv")
PriorRAD = load_table(".autofit_sessions/cdisc9_clinical_steered/data/PriorRAD.csv")
PriorSUR = load_table(".autofit_sessions/cdisc9_clinical_steered/data/PriorSUR.csv")
extra_tables = {"ECOG": ECOG, "VS": VS, "ECG": ECG, "QS1": QS1, "QS2": QS2, "PriorMED": PriorMED, "PriorRAD": PriorRAD, "PriorSUR": PriorSUR}
# The column each table joins to the rows on; a table not named is reference data.
join_keys = {"ECOG": "USUBJID", "VS": "USUBJID", "ECG": "USUBJID", "QS1": "USUBJID", "QS2": "USUBJID", "PriorMED": "USUBJID", "PriorRAD": "USUBJID", "PriorSUR": "USUBJID"}


LANDMARK = 99.0


def _first_last(tbl, day, cols):
    t = tbl[tbl[day] <= LANDMARK].sort_values(["USUBJID", day])
    g = t.groupby("USUBJID")[cols]
    return g.first(), g.last(), g.max(), g.min()


def _slopes(tbl, day, cols):
    """Per-patient least-squares slope (units/day) up to the landmark, vectorized."""
    t = tbl[tbl[day] <= LANDMARK].copy()
    d = t[day].astype(float)
    t["_dm"] = d - t.groupby("USUBJID")[day].transform("mean")
    res = {}
    for c in cols:
        v = t[c].astype(float)
        vm = v - t.groupby("USUBJID")[c].transform("mean")
        num = (t["_dm"] * vm).groupby(t["USUBJID"]).sum()
        den = (t["_dm"] ** 2).groupby(t["USUBJID"]).sum()
        res[c] = num / den.replace(0, np.nan)
    return pd.DataFrame(res)


class TrajectoryFeatures(ExtraTablesTransformer):
    """Day-0 -> Day-99 change features per patient; no visit/row counts."""

    def build_features(self, X, extra_tables):
        X = X.copy()
        X["USUBJID"] = X["USUBJID"].astype(str)
        out = pd.DataFrame(index=X["USUBJID"].unique())

        f, l, mx, mn = _first_last(extra_tables["ECOG"], "ECOGDAY", ["ECOG"])
        out["ecog_delta"] = l["ECOG"] - f["ECOG"]
        out["ecog_max99"] = mx["ECOG"]
        out["ecog_last99"] = l["ECOG"]

        qcols = ["QLQC30_GLOBAL", "QLQC30_FATIGUE", "QLQC30_PAIN"]
        f, l, mx, mn = _first_last(extra_tables["QS1"], "QSDAY", qcols)
        for c in qcols:
            out[c.lower() + "_delta"] = l[c] - f[c]
            out[c.lower() + "_base"] = f[c]
        q2 = ["BR23_SYS_THERAPY_SYMPTOMS", "BR23_FUNCTIONAL"]
        f, l, mx, mn = _first_last(extra_tables["QS2"], "QSDAY", q2)
        for c in q2:
            out[c.lower() + "_delta"] = l[c] - f[c]
            out[c.lower() + "_base"] = f[c]

        vcols = ["WEIGHT_KG", "PULSE_BPM", "SYSBP_MMHG"]
        f, l, mx, mn = _first_last(extra_tables["VS"], "VSTESTDAY", vcols)
        out["weight_pct_change"] = (l["WEIGHT_KG"] - f["WEIGHT_KG"]) / f["WEIGHT_KG"].replace(0, np.nan)
        out["weight_base"] = f["WEIGHT_KG"]
        out["pulse_delta"] = l["PULSE_BPM"] - f["PULSE_BPM"]
        out["sbp_delta"] = l["SYSBP_MMHG"] - f["SYSBP_MMHG"]
        out["shock_index_last"] = l["PULSE_BPM"] / l["SYSBP_MMHG"].replace(0, np.nan)

        f, l, mx, mn = _first_last(extra_tables["ECG"], "ECGDAY", ["QTCF_MS"])
        out["qtcf_max_shift"] = mx["QTCF_MS"] - f["QTCF_MS"]

        med = extra_tables["PriorMED"].copy()
        med["dur"] = med["PTMEDENDDAY"] - med["PTMEDSTARTDAY"]
        med["prog"] = (med["PTMEDREAS"].astype(str).str.upper() == "PROGRESSION") | (
            med["PTMEDBRESP"].astype(str).str.upper() == "PD")
        med["meta"] = med["PTMEDSET"].astype(str).str.upper() == "METASTATIC"
        gm = med.groupby("USUBJID")
        out["prior_n_regimens"] = gm["PTMEDNAM"].nunique()
        out["prior_min_dur"] = gm["dur"].min()
        out["prior_endocrine_resist"] = gm["prog"].max().astype(float)
        out["prior_meta_line"] = gm["meta"].max().astype(float)
        out["prior_last_end"] = gm["PTMEDENDDAY"].max()

        rad = extra_tables["PriorRAD"].copy()
        out["prior_rad_palliative"] = rad.groupby("USUBJID")["RADIOSET"].apply(
            lambda s: float((s.astype(str).str.upper() == "PALLIATIVE").any()))
        out["has_prior_rad"] = rad.groupby("USUBJID")["RADIOSET"].size().clip(upper=1).astype(float)

        sur = extra_tables["PriorSUR"].copy()
        sur["resid"] = (sur["SURGERYRESIDIS"].astype(str).str.upper() != "R0").astype(float)
        gs = sur.groupby("USUBJID")
        out["surgery_residual"] = gs["resid"].max()
        out["surgery_day"] = gs["SURGERYDAY"].max()

        for tname, day, cols in [("ECOG", "ECOGDAY", ["ECOG"]),
                                 ("QS1", "QSDAY", ["QLQC30_GLOBAL", "QLQC30_FATIGUE", "QLQC30_PAIN"]),
                                 ("QS2", "QSDAY", ["BR23_SYS_THERAPY_SYMPTOMS", "BR23_FUNCTIONAL"]),
                                 ("VS", "VSTESTDAY", ["WEIGHT_KG", "PULSE_BPM", "SYSBP_MMHG"]),
                                 ("ECG", "ECGDAY", ["QTCF_MS"])]:
            sl = _slopes(extra_tables[tname], day, cols)
            for c in cols:
                out[c.lower() + "_slope"] = sl[c]
        f, l, mx, mn = _first_last(extra_tables["QS1"], "QSDAY", ["QLQC30_GLOBAL", "QLQC30_FATIGUE", "QLQC30_PAIN"])
        out["qlq_global_worst_drop"] = mn["QLQC30_GLOBAL"] - f["QLQC30_GLOBAL"]
        out["qlq_fatigue_worst_rise"] = mx["QLQC30_FATIGUE"] - f["QLQC30_FATIGUE"]
        out["qlq_pain_worst_rise"] = mx["QLQC30_PAIN"] - f["QLQC30_PAIN"]
        f, l, mx, mn = _first_last(extra_tables["VS"], "VSTESTDAY", ["WEIGHT_KG", "PULSE_BPM"])
        out["weight_worst_pct"] = (mn["WEIGHT_KG"] - f["WEIGHT_KG"]) / f["WEIGHT_KG"].replace(0, np.nan)
        out["pulse_max_rise"] = mx["PULSE_BPM"] - f["PULSE_BPM"]
        f, l, mx, mn = _first_last(extra_tables["ECOG"], "ECOGDAY", ["ECOG"])
        out["ecog_worsened"] = (mx["ECOG"] > f["ECOG"]).astype(float)

        X = X.merge(out, left_on="USUBJID", right_index=True, how="left")
        for c in ["prior_n_regimens", "prior_endocrine_resist", "prior_meta_line",
                  "has_prior_rad", "prior_rad_palliative"]:
            X[c] = X[c].fillna(0.0)
        X["has_surgery"] = X["surgery_residual"].notna().astype(float)

        X["pgr_er_ratio"] = X["PGR_PCT"] / (X["ER_PCT"] + 5.0)
        X["log_ldh"] = np.log1p(X["LDH_BASE"])
        X["log_ca153"] = np.log1p(X["CA153_BASE"])
        X["met_burden"] = 2 * X["LIVER_METS"] + X["VISCERAL_METS"] - X["BONE_ONLY_METS"]

        drop = [c for c in X.columns if c.startswith("n_") or c in ("STUDYTYPE", "USUBJID")]
        return X.drop(columns=drop)

class CensoringTrust(BaseEstimator, TransformerMixin):
    """Label reliability: 1 for observed events, lower for early/ambiguous censored rows."""

    def fit(self, X, y=None):
        return self

    def fit_transform(self, X, y=None):
        if y is None:
            return X.assign(trust=1.0)
        if isinstance(y, pd.DataFrame):
            yv = y["y_surv_risk"] if "y_surv_risk" in y.columns else y.iloc[:, 0]
        else:
            yv = np.asarray(y)
            yv = yv[:, 0] if yv.ndim == 2 else yv
        yv = np.asarray(yv, dtype=np.float64)
        is_event = (np.abs(np.round(yv * 1e5).astype(np.int64)) % 2) == 1
        trust = np.where(is_event, 1.0,
                         np.clip(1.0 - np.exp(-0.5 * np.square(np.minimum(yv, 0.0))), 0.12, 1.0))
        return X.assign(trust=trust)

    def transform(self, X):
        return X.assign(trust=1.0)


pipeline = Pipeline([
    ("features", TrajectoryFeatures(extra_tables=extra_tables, join_keys=join_keys)),
    ("trust", CensoringTrust()),
    ("model", get_model("tabpfn-regressor", label_reliability_column="trust")),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target=['y_surv_risk', 'PROGRESS', 'PROGRESSDAY'],
    task="regression",
    metric="harrell_c_index",
    custom_metric_path=".autofit_sessions/cdisc9_clinical_steered/custom_metric.py",
    experiment_name="trajectory_slopes_worst",
    description="Add per-patient least-squares slopes to Day 99 for ECOG/QLQ-C30/BR23/vitals/QTcF plus worst-value deteriorations (min QoL, max fatigue/pain, min weight %, max pulse rise, ECOG worsened flag); no visit counts; keeps censoring trust",
    based_on="004_user_censoring_trust",
    single_fold=False,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
