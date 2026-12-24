"""Fast O(N log N) Harrell's C-index, Stratified C-index, and IPCW Uno C-index."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike


def decode_survival_target(
    y: ArrayLike | pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Extract (event, time, stratum) from multi-column survival y or signed time.

    Supported formats:
    1. DataFrame / 2D array with >= 3 columns: `[y_surrogate, event, time, (stratum)]`
    2. DataFrame with named columns containing `PROGRESS`/`event` and `PROGRESSDAY`/`time`
    3. 1D signed survival encoding: `+time` for observed events, `-time` for censored rows
    """
    if isinstance(y, pd.DataFrame):
        cols_upper = {str(c).upper(): c for c in y.columns}
        if "PROGRESS" in cols_upper and "PROGRESSDAY" in cols_upper:
            event = np.asarray(y[cols_upper["PROGRESS"]], dtype=float) > 0.5
            time = np.asarray(y[cols_upper["PROGRESSDAY"]], dtype=float)
            stratum = (
                np.asarray(y[cols_upper["STUDYTYPE"]])
                if "STUDYTYPE" in cols_upper
                else None
            )
            return event, time, stratum
        if "EVENT" in cols_upper and "TIME" in cols_upper:
            event = np.asarray(y[cols_upper["EVENT"]], dtype=float) > 0.5
            time = np.asarray(y[cols_upper["TIME"]], dtype=float)
            stratum = (
                np.asarray(y[cols_upper["STRATUM"]])
                if "STRATUM" in cols_upper
                else None
            )
            return event, time, stratum
        arr = y.to_numpy()
    else:
        arr = np.asarray(y)

    if arr.ndim == 2 and arr.shape[1] >= 3:
        event = np.asarray(arr[:, 1], dtype=float) > 0.5
        time = np.asarray(arr[:, 2], dtype=float)
        stratum = arr[:, 3] if arr.shape[1] >= 4 else None
        return event, time, stratum

    if arr.ndim == 2 and arr.shape[1] == 2:
        event = np.asarray(arr[:, 0], dtype=float) > 0.5
        time = np.asarray(arr[:, 1], dtype=float)
        return event, time, None

    signed = np.asarray(arr, dtype=float).reshape(-1)
    event = signed > 0
    time = np.abs(signed)
    return event, time, None


def harrell_cindex(
    event: ArrayLike,
    time: ArrayLike,
    risk_score: ArrayLike,
    weights: ArrayLike | None = None,
) -> float:
    """Compute Harrell's Concordance Index in O(N log N) using a Fenwick tree.

    Higher `risk_score` predicts earlier event occurrence (shorter survival time).
    Comparable pairs (i, j) are those where `event[i] == True` and either
    `time[i] < time[j]` or (`time[i] == time[j]` and `event[j] == False`).
    Tied risk scores contribute 0.5.

    When `weights` (e.g., Uno's IPCW weights `1 / G(T_i)^2`) are supplied for event
    rows `i`, computes the weighted concordance ratio.
    """
    ev = np.asarray(event, dtype=bool).reshape(-1)
    tm = np.asarray(time, dtype=np.float64).reshape(-1)
    rk = np.asarray(risk_score, dtype=np.float64).reshape(-1)
    n = len(tm)
    if n < 2 or not ev.any():
        return 0.5

    if weights is None:
        w = np.ones(n, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64).reshape(-1)

    # Replace NaNs in predictions with median finite prediction (or 0.0)
    if not np.isfinite(rk).all():
        finite = rk[np.isfinite(rk)]
        fill = float(np.median(finite)) if len(finite) else 0.0
        rk = np.where(np.isfinite(rk), rk, fill)

    # Coordinate-compress risk scores to 1..M for Fenwick tree indexing
    uniq_rk, comp_rk = np.unique(rk, return_inverse=True)
    m = len(uniq_rk)
    comp_rk_1 = comp_rk + 1  # 1-indexed

    # Sort indices by descending time; within identical time, censored (0) before event (1)
    order = np.lexsort((ev.astype(np.int8), -tm))
    tm_sorted = tm[order]
    ev_sorted = ev[order]
    rk_sorted = comp_rk_1[order]
    w_sorted = w[order]

    bit = np.zeros(m + 2, dtype=np.float64)
    exact = np.zeros(m + 2, dtype=np.float64)
    in_tree = 0.0

    concordant = 0.0
    comparable = 0.0

    idx = 0
    while idx < n:
        t_cur = tm_sorted[idx]
        end = idx + 1
        while end < n and tm_sorted[end] == t_cur:
            end += 1

        # Split [idx, end) into censored rows first, then event rows
        mid = idx
        while mid < end and not ev_sorted[mid]:
            r = int(rk_sorted[mid])
            exact[r] += 1.0
            in_tree += 1.0
            pos = r
            while pos <= m:
                bit[pos] += 1.0
                pos += pos & (-pos)
            mid += 1

        # Query all event rows at t_cur against everything currently in tree
        if mid < end and in_tree > 0.0:
            for k in range(mid, end):
                r = int(rk_sorted[k])
                wk = w_sorted[k]
                if wk <= 0.0:
                    continue
                less = 0.0
                pos = r - 1
                while pos > 0:
                    less += bit[pos]
                    pos -= pos & (-pos)
                eq = exact[r]
                concordant += wk * (less + 0.5 * eq)
                comparable += wk * in_tree

        # Insert all event rows at t_cur into tree for strictly earlier event times
        for k in range(mid, end):
            r = int(rk_sorted[k])
            exact[r] += 1.0
            in_tree += 1.0
            pos = r
            while pos <= m:
                bit[pos] += 1.0
                pos += pos & (-pos)

        idx = end

    if comparable <= 0.0:
        return 0.5
    return float(concordant / comparable)


def stratified_harrell_cindex(
    event: ArrayLike,
    time: ArrayLike,
    risk_score: ArrayLike,
    stratum: ArrayLike | None = None,
) -> float:
    """Equally weighted mean of Harrell's C-index across strata (Novartis metric).

    Matches Kaggle's Novartis Breast Cancer Progression metric:
    `0.5 * C_index(STUDYTYPE == 1) + 0.5 * C_index(STUDYTYPE == 2)` when both
    strata contain comparable pairs; automatically averages over all valid strata.
    """
    ev = np.asarray(event, dtype=bool).reshape(-1)
    tm = np.asarray(time, dtype=np.float64).reshape(-1)
    rk = np.asarray(risk_score, dtype=np.float64).reshape(-1)
    if stratum is None:
        return harrell_cindex(ev, tm, rk)

    st = np.asarray(stratum).reshape(-1)
    scores = []
    for val in pd.unique(st):
        mask = st == val
        if mask.sum() >= 2 and ev[mask].any():
            scores.append(harrell_cindex(ev[mask], tm[mask], rk[mask]))
    if not scores:
        return harrell_cindex(ev, tm, rk)
    return float(np.mean(scores))


def _kaplan_meier_censoring_survival(
    event: np.ndarray, time: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate censoring survival G(t) = P(C > t) via Kaplan-Meier on (1 - event)."""
    order = np.argsort(time, kind="mergesort")
    t_s = time[order]
    c_s = ~event[order]  # censoring indicator

    uniq_t = np.unique(t_s)
    g_vals = np.ones(len(uniq_t), dtype=np.float64)
    g_running = 1.0

    for idx_t, t_val in enumerate(uniq_t):
        at_risk = float(np.sum(t_s >= t_val))
        # In KM for censoring, clinical events at t_val leave risk set right before censoring tie
        d_cens = float(np.sum((t_s == t_val) & c_s))
        if at_risk > 0 and d_cens > 0:
            g_running *= max(1.0 - d_cens / at_risk, 1e-6)
        g_vals[idx_t] = max(g_running, 1e-3)

    return uniq_t, g_vals


def uno_ipcw_cindex(
    event_train: ArrayLike,
    time_train: ArrayLike,
    event_eval: ArrayLike,
    time_eval: ArrayLike,
    risk_score: ArrayLike,
    tau: float | None = None,
) -> float:
    """Uno's IPCW C-index weighting observed events by 1 / G_train(T_i-)^2."""
    ev_tr = np.asarray(event_train, dtype=bool).reshape(-1)
    tm_tr = np.asarray(time_train, dtype=np.float64).reshape(-1)
    ev_ev = np.asarray(event_eval, dtype=bool).reshape(-1)
    tm_ev = np.asarray(time_eval, dtype=np.float64).reshape(-1)
    rk = np.asarray(risk_score, dtype=np.float64).reshape(-1)

    uniq_t, g_vals = _kaplan_meier_censoring_survival(ev_tr, tm_tr)
    if tau is None:
        tau = float(np.quantile(tm_tr, 0.90))

    # G(T_i-) uses left-continuous KM estimate just prior to T_i
    pos = np.searchsorted(uniq_t, tm_ev, side="left") - 1
    g_minus = np.where(pos >= 0, g_vals[np.clip(pos, 0, len(g_vals) - 1)], 1.0)
    g_minus = np.clip(g_minus, 0.05, 1.0)

    weights = np.where(ev_ev & (tm_ev <= tau), 1.0 / (g_minus**2), 0.0)
    if not (weights > 0).any():
        return harrell_cindex(ev_ev, tm_ev, rk)
    return harrell_cindex(ev_ev, tm_ev, rk, weights=weights)
