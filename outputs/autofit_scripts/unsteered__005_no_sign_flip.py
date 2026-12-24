"""Experiment template (multi-table).

Extra tables are available via ExtraTablesTransformer. Subclass it
and override build_features() to engineer features from lookup tables:

    from autofit.core import ExtraTablesTransformer

    class MyFeatures(ExtraTablesTransformer):
        def build_features(self, X, extra_tables):
            table = extra_tables["ECOG"]
            ...  # join a keyed table on its key; learn from a reference table whole
            return features

    pipeline = Pipeline([
        ("features", MyFeatures(extra_tables=extra_tables, join_keys=join_keys)),
        ("model", get_model("tabpfn-regressor", categorical_features=["STUDYTYPE"], inference_config={"REGRESSION_TARGET_SIGN_FLIP": False})),
    ])

Extra tables are stored inside the transformer and survive clone() during
cross-validation and serialization for deployment. Always pass
join_keys=join_keys: a keyed table then reaches build_features() with only
the rows of the entities being transformed.
"""
import pandas as pd
from sklearn.pipeline import Pipeline

from autofit.core import ExtraTablesTransformer, evaluate, get_model, load_table

# Load extra tables
ECOG = load_table(".autofit_sessions/cdisc9_unsteered/data/ECOG.csv")
VS = load_table(".autofit_sessions/cdisc9_unsteered/data/VS.csv")
ECG = load_table(".autofit_sessions/cdisc9_unsteered/data/ECG.csv")
QS1 = load_table(".autofit_sessions/cdisc9_unsteered/data/QS1.csv")
QS2 = load_table(".autofit_sessions/cdisc9_unsteered/data/QS2.csv")
PriorMED = load_table(".autofit_sessions/cdisc9_unsteered/data/PriorMED.csv")
PriorRAD = load_table(".autofit_sessions/cdisc9_unsteered/data/PriorRAD.csv")
PriorSUR = load_table(".autofit_sessions/cdisc9_unsteered/data/PriorSUR.csv")
extra_tables = {"ECOG": ECOG, "VS": VS, "ECG": ECG, "QS1": QS1, "QS2": QS2, "PriorMED": PriorMED, "PriorRAD": PriorRAD, "PriorSUR": PriorSUR}
# The column each table joins to the rows on; a table not named is reference data.
join_keys = {"ECOG": "USUBJID", "VS": "USUBJID", "ECG": "USUBJID", "QS1": "USUBJID", "QS2": "USUBJID", "PriorMED": "USUBJID", "PriorRAD": "USUBJID", "PriorSUR": "USUBJID"}


import numpy as np

def _long_agg(tbl, day, cols, prefix):
    tbl = tbl.sort_values(["USUBJID", day])
    g = tbl.groupby("USUBJID")
    out = {}
    for c in cols:
        out[f"{prefix}_{c}_mean"] = g[c].mean()
        out[f"{prefix}_{c}_min"] = g[c].min()
        out[f"{prefix}_{c}_max"] = g[c].max()
        out[f"{prefix}_{c}_std"] = g[c].std()
        first = g[c].first(); last = g[c].last()
        out[f"{prefix}_{c}_first"] = first
        out[f"{prefix}_{c}_last"] = last
        out[f"{prefix}_{c}_delta"] = last - first
        d0 = g[day].first(); d1 = g[day].last()
        out[f"{prefix}_{c}_slope"] = (last - first) / (d1 - d0).replace(0, np.nan)
    out[f"{prefix}_n"] = g.size()
    out[f"{prefix}_lastday"] = g[day].max()
    return pd.DataFrame(out)


class DFSFeatures(ExtraTablesTransformer):
    def build_features(self, X, extra_tables):
        X = X.copy()
        parts = [
            _long_agg(extra_tables["ECOG"], "ECOGDAY", ["ECOG"], "ecog"),
            _long_agg(extra_tables["VS"], "VSTESTDAY", ["WEIGHT_KG", "PULSE_BPM", "SYSBP_MMHG"], "vs"),
            _long_agg(extra_tables["ECG"], "ECGDAY", ["QTCF_MS", "QRSINTERV", "PRINTERV"], "ecg"),
            _long_agg(extra_tables["QS1"], "QSDAY", ["QLQC30_GLOBAL", "QLQC30_FATIGUE", "QLQC30_PAIN"], "qs1"),
            _long_agg(extra_tables["QS2"], "QSDAY", ["BR23_SYS_THERAPY_SYMPTOMS", "BR23_FUNCTIONAL"], "qs2"),
        ]
        m = extra_tables["PriorMED"].copy()
        m["dur"] = m["PTMEDENDDAY"] - m["PTMEDSTARTDAY"]
        g = m.groupby("USUBJID")
        med = pd.DataFrame({
            "med_n": g.size(),
            "med_nuniq": g["PTMEDNAM"].nunique(),
            "med_dur_mean": g["dur"].mean(),
            "med_dur_max": g["dur"].max(),
            "med_last_end": g["PTMEDENDDAY"].max(),
            "med_first_start": g["PTMEDSTARTDAY"].min(),
        })
        for col, vals in [("PTMEDSET", ["ADJUVANT", "METASTATIC", "NEOADJUVANT"]),
                          ("PTMEDBRESP", ["CR", "PR", "SD", "PD"]),
                          ("PTMEDREAS", ["COMPLETED", "PROGRESSION", "TOXICITY"])]:
            for v in vals:
                med[f"med_{col}_{v}"] = (m[col].astype(str).str.upper() == v).groupby(m["USUBJID"]).sum()
        med["med_metastatic_lines"] = med["med_PTMEDSET_METASTATIC"]
        for v in ["L02B", "L01"]:
            med[f"med_atc_{v}"] = m["CMATC"].astype(str).str.startswith(v).groupby(m["USUBJID"]).sum()
        parts.append(med)
        r = extra_tables["PriorRAD"].copy()
        g = r.groupby("USUBJID")
        parts.append(pd.DataFrame({"rad_n": g.size(), "rad_last_end": g["RADIOENDDAY"].max(),
                                   "rad_dur": (r["RADIOENDDAY"] - r["RADIOSTARTDAY"]).groupby(r["USUBJID"]).sum()}))
        s = extra_tables["PriorSUR"].copy()
        s["resid_rank"] = s["SURGERYRESIDIS"].map({"R0": 0, "R1": 1, "MACROSCOPIC": 2})
        g = s.groupby("USUBJID")
        parts.append(pd.DataFrame({"sur_n": g.size(), "sur_last": g["SURGERYDAY"].max(),
                                   "sur_resid_max": g["resid_rank"].max()}))
        agg = pd.concat(parts, axis=1)
        agg.index.name = "USUBJID"
        agg = agg.reset_index()
        out = X.merge(agg, on="USUBJID", how="left")
        for c in ["med_n", "rad_n", "sur_n"]:
            out[c] = out[c].fillna(0)
        out.index = X.index
        return out.drop(columns=["USUBJID"])

pipeline = Pipeline([
    ("features", DFSFeatures(extra_tables=extra_tables, join_keys=join_keys)),
    ("model", get_model("tabpfn-regressor", categorical_features=["STUDYTYPE"], inference_config={"REGRESSION_TARGET_SIGN_FLIP": False})),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target=['y_surv_risk', 'PROGRESS', 'PROGRESSDAY'],
    task="regression",
    metric="harrell_c_index",
    custom_metric_path=".autofit_sessions/cdisc9_unsteered/custom_metric.py",
    experiment_name="no_target_sign_flip", based_on="003_cat_studytype",
    description="003 with REGRESSION_TARGET_SIGN_FLIP=False: risk target may be asymmetric, so mirrored target may look unlike the real one",
    single_fold=False,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
