"""Self-contained Autofit custom metric file for Stratified Harrell's C-index.

Designed to be passed as `metric_file` to `Autofit` or `autofit start --metric-file`.
Contains zero imports outside the Python standard library, NumPy, and Pandas so
Autofit can copy it into a session directory and cloudpickle it by value.

Supports:
1. Multi-column `y = DataFrame([y_risk, PROGRESS, PROGRESSDAY, (STUDYTYPE)])`
2. Single-column signed survival `y_surv = +PROGRESSDAY` (event) / `-PROGRESSDAY` (censored)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "harrell_c_index"
GREATER_IS_BETTER = True
OUTPUT_TYPE = "mean"
DESCRIPTION = (
    "Stratified Harrell's Concordance Index (C-index) for right-censored "
    "time-to-progression survival ranking (higher predicted score = earlier progression)."
)


def _decode(y_true: object) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    if isinstance(y_true, pd.DataFrame):
        upper = {str(c).upper(): c for c in y_true.columns}
        if "PROGRESS" in upper and "PROGRESSDAY" in upper:
            ev = np.asarray(y_true[upper["PROGRESS"]], dtype=float) > 0.5
            tm = np.asarray(y_true[upper["PROGRESSDAY"]], dtype=float)
            st = (
                np.asarray(y_true[upper["STUDYTYPE"]])
                if "STUDYTYPE" in upper
                else None
            )
            return ev, tm, st
        if "EVENT" in upper and "TIME" in upper:
            ev = np.asarray(y_true[upper["EVENT"]], dtype=float) > 0.5
            tm = np.asarray(y_true[upper["TIME"]], dtype=float)
            st = np.asarray(y_true[upper["STRATUM"]]) if "STRATUM" in upper else None
            return ev, tm, st
        arr = y_true.to_numpy()
    else:
        arr = np.asarray(y_true)

    if arr.ndim == 2 and arr.shape[1] >= 3:
        ev = np.asarray(arr[:, 1], dtype=float) > 0.5
        tm = np.asarray(arr[:, 2], dtype=float)
        st = arr[:, 3] if arr.shape[1] >= 4 else None
        return ev, tm, st
    if arr.ndim == 2 and arr.shape[1] == 2:
        return np.asarray(arr[:, 0], dtype=float) > 0.5, np.asarray(arr[:, 1], dtype=float), None

    signed = np.asarray(arr, dtype=float).reshape(-1)
    return signed > 0, np.abs(signed), None


def _cindex_1d(ev: np.ndarray, tm: np.ndarray, rk: np.ndarray) -> float:
    n = len(tm)
    if n < 2 or not ev.any():
        return 0.5
    if not np.isfinite(rk).all():
        fin = rk[np.isfinite(rk)]
        fill = float(np.median(fin)) if len(fin) else 0.0
        rk = np.where(np.isfinite(rk), rk, fill)

    uniq_rk, comp = np.unique(rk, return_inverse=True)
    m = len(uniq_rk)
    comp1 = comp + 1

    order = np.lexsort((ev.astype(np.int8), -tm))
    tm_s = tm[order]
    ev_s = ev[order]
    rk_s = comp1[order]

    bit = np.zeros(m + 2, dtype=np.float64)
    exact = np.zeros(m + 2, dtype=np.float64)
    in_tree = 0.0
    conc = 0.0
    comp_pairs = 0.0

    idx = 0
    while idx < n:
        t_cur = tm_s[idx]
        end = idx + 1
        while end < n and tm_s[end] == t_cur:
            end += 1

        mid = idx
        while mid < end and not ev_s[mid]:
            r = int(rk_s[mid])
            exact[r] += 1.0
            in_tree += 1.0
            p = r
            while p <= m:
                bit[p] += 1.0
                p += p & (-p)
            mid += 1

        if mid < end and in_tree > 0.0:
            for k in range(mid, end):
                r = int(rk_s[k])
                less = 0.0
                p = r - 1
                while p > 0:
                    less += bit[p]
                    p -= p & (-p)
                conc += less + 0.5 * exact[r]
                comp_pairs += in_tree

        for k in range(mid, end):
            r = int(rk_s[k])
            exact[r] += 1.0
            in_tree += 1.0
            p = r
            while p <= m:
                bit[p] += 1.0
                p += p & (-p)
        idx = end

    return float(conc / comp_pairs) if comp_pairs > 0.0 else 0.5


def score(
    y_true: object,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
    y_train: object = None,
) -> float:
    """Compute Stratified Harrell's C-index on predictions `y_pred`."""
    ev, tm, st = _decode(y_true)
    rk = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if st is None:
        return _cindex_1d(ev, tm, rk)

    st_arr = np.asarray(st).reshape(-1)
    parts = []
    for val in pd.unique(st_arr):
        mask = st_arr == val
        if mask.sum() >= 2 and ev[mask].any():
            parts.append(_cindex_1d(ev[mask], tm[mask], rk[mask]))
    if not parts:
        return _cindex_1d(ev, tm, rk)
    return float(np.mean(parts))
