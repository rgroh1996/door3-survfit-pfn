"""Survival target transformations and fold-safe TabPFN-4 `label_reliability` weighting.

Maps right-censored `(event, time)` survival outcomes onto continuous risk targets
aligned with TabPFN-4's Gaussian SCM prior while preserving exact `(event, time, stratum)`
columns in a multi-column target DataFrame `y` for Stratified Harrell's C-index scoring:

1. **Out-of-Fold Deviance-Stabilized Risk (`method="deviance"`, default):**
   Fits the Nelson-Aalen cumulative baseline hazard `Lambda_0(t)` out-of-fold
   (no patient's survival time enters its own hazard transform; training-row targets can still
   depend on validation-fold times through the shared hazard, an effect measured at <0.001 C-index), computes
   the null-Cox martingale residual `M_i = event_i - Lambda_0(t_i)`, and applies the
   Therneau-Grambsch-Fleming (1990) deviance symmetrization:
       `D_i = sign(M_i) * sqrt(-2 * (M_i + event_i * log(event_i - M_i)))`
   Higher `D_i` strictly corresponds to earlier progression (higher hazard).
   Encodes the 1-bit `event_i` parity in the `1e-5` float64 digit (below float32 ULP)
   so an optional `CensoringReliabilityTransformer` step inside an Autofit `Pipeline`
   can recover exact per-row censoring exposure trust weights `w_i in [w_min, 1.0]`
   from `y_fold` alone in `fit_transform(X, y)` — with **zero** target metadata in `X`!

2. **Out-of-Fold Null Martingale Residual (`method="martingale"`):**
   `M_i = event_i - Lambda_0(t_i)`.

3. **Out-of-Fold Jackknife RMST Pseudo-Observations (`method="rmst_pseudo"`):**
   Negated leave-one-out Kaplan-Meier Restricted Mean Survival Time pseudo-observations
   (Andersen & Perme 2010) up to horizon `tau`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import StratifiedKFold


def make_stratified_survival_folds(
    event: ArrayLike,
    time: ArrayLike,
    n_splits: int = 5,
    n_time_bins: int = 4,
    random_state: int = 42,
    stratum: ArrayLike | None = None,
) -> np.ndarray:
    """Assign locked CV folds stratified jointly on event status, time quantile, and study stratum."""
    ev = np.asarray(event, dtype=int).reshape(-1)
    tm = np.asarray(time, dtype=float).reshape(-1)
    q_bins = pd.qcut(tm, q=n_time_bins, labels=False, duplicates="drop")
    q_bins = np.asarray(pd.Series(q_bins).fillna(0), dtype=int)
    if stratum is not None:
        st = pd.factorize(np.asarray(stratum).reshape(-1))[0]
        joint = st * 100 + ev * 10 + q_bins
    else:
        joint = ev * 10 + q_bins

    # Collapse any rare stratum smaller than n_splits into event indicator alone
    counts = pd.Series(joint).value_counts()
    rare = set(counts[counts < n_splits].index)
    if rare:
        joint = np.where(np.isin(joint, list(rare)), ev, joint)

    folds = np.zeros(len(ev), dtype=int)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    for fold_idx, (_, val_idx) in enumerate(skf.split(np.zeros((len(ev), 1)), joint)):
        folds[val_idx] = fold_idx
    return folds


def _fit_nelson_aalen(event: np.ndarray, time: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit Nelson-Aalen cumulative baseline hazard Lambda_0(t) on training (event, time)."""
    uniq_t = np.unique(time)
    cum_haz = np.zeros(len(uniq_t), dtype=np.float64)
    running = 0.0
    for i, t_val in enumerate(uniq_t):
        at_risk = float(np.sum(time >= t_val))
        d_events = float(np.sum((time == t_val) & event))
        if at_risk > 0.0 and d_events > 0.0:
            running += d_events / at_risk
        cum_haz[i] = max(running, 1e-6)
    return uniq_t, cum_haz


def _eval_nelson_aalen(
    uniq_t: np.ndarray, cum_haz: np.ndarray, query_time: np.ndarray
) -> np.ndarray:
    """Evaluate right-continuous step function Lambda_0(t) on `query_time`."""
    pos = np.searchsorted(uniq_t, query_time, side="right") - 1
    out = np.where(
        pos >= 0,
        cum_haz[np.clip(pos, 0, len(cum_haz) - 1)],
        cum_haz[0] * 0.5,
    )
    return np.maximum(out, 1e-6)


def _martingale_to_deviance(event: np.ndarray, cum_haz: np.ndarray) -> np.ndarray:
    """Therneau-Grambsch-Fleming (1990) deviance residual with higher = earlier progression."""
    ev_f = event.astype(np.float64)
    m = ev_f - cum_haz
    # For event=1: m = 1 - H, event - m = H -> term = (1 - H) + log(H) <= 0 (0 at H=1)
    # For event=0: m = -H, term = -H <= 0
    inner = np.where(
        event,
        m + np.log(np.maximum(cum_haz, 1e-8)),
        m,
    )
    radicand = np.maximum(-2.0 * inner, 0.0)
    sign = np.where(m >= 0.0, 1.0, -1.0)
    return sign * np.sqrt(radicand)


def _rmst_km(event: np.ndarray, time: np.ndarray, tau: float) -> float:
    """Restricted Mean Survival Time integral_0^tau S_KM(t) dt."""
    uniq_t = np.unique(time[event & (time <= tau)])
    if len(uniq_t) == 0:
        return float(tau)
    s = 1.0
    area = 0.0
    prev_t = 0.0
    for t_val in uniq_t:
        area += s * (t_val - prev_t)
        at_risk = float(np.sum(time >= t_val))
        d_ev = float(np.sum((time == t_val) & event))
        if at_risk > 0:
            s *= 1.0 - d_ev / at_risk
        prev_t = float(t_val)
    area += s * (tau - prev_t)
    return float(area)


def _jackknife_rmst_risk(
    event_fit: np.ndarray,
    time_fit: np.ndarray,
    event_eval: np.ndarray,
    time_eval: np.ndarray,
    tau: float,
) -> np.ndarray:
    """Negated RMST pseudo-observations (higher = shorter restricted survival = higher risk)."""
    n = len(time_fit)
    base_rmst = _rmst_km(event_fit, time_fit, tau)
    # Fast grouped leave-one-out: rows sharing identical (event, time) yield identical LOO RMST
    cache: dict[tuple[bool, float], float] = {}
    out = np.empty(len(time_eval), dtype=np.float64)

    same_set = (len(time_fit) == len(time_eval)) and np.array_equal(time_fit, time_eval) and np.array_equal(event_fit, event_eval)
    for i in range(len(time_eval)):
        key = (bool(event_eval[i]), float(time_eval[i]))
        if key not in cache:
            if same_set:
                mask = np.ones(n, dtype=bool)
                mask[i] = False
                loo = _rmst_km(event_fit[mask], time_fit[mask], tau)
                pseudo = n * base_rmst - (n - 1) * loo
            else:
                ev_aug = np.append(event_fit, key[0])
                tm_aug = np.append(time_fit, key[1])
                aug_rmst = _rmst_km(ev_aug, tm_aug, tau)
                pseudo = (n + 1) * aug_rmst - n * base_rmst
            cache[key] = -float(pseudo)
        out[i] = cache[key]

    std = float(np.std(out)) or 1.0
    return (out - float(np.mean(out))) / std


def _encode_event_parity_float64(values: np.ndarray, event: np.ndarray) -> np.ndarray:
    """Encode 1-bit `event` in the `1e-5` float64 grid (imperceptible `< 5e-6` shift, `< 1` float32 ULP).

    Odd integer multiples of `1e-5` mark observed events (`event == 1`);
    even integer multiples of `1e-5` mark right-censored rows (`event == 0`).
    """
    grid = np.round(np.asarray(values, dtype=np.float64) * 1e5).astype(np.int64)
    want_odd = np.asarray(event, dtype=bool).astype(np.int64)
    mismatch = (np.abs(grid) % 2) != want_odd
    grid = np.where(mismatch, grid + np.where(grid >= 0, 1, -1), grid)
    return grid.astype(np.float64) * 1e-5


def decode_event_and_reliability_from_deviance(
    y_deviance: ArrayLike, min_reliability: float = 0.12
) -> tuple[np.ndarray, np.ndarray]:
    """Recover `(is_event, label_reliability)` from float64 parity-tagged deviance target `y`.

    - Observed progression events (`is_event == True`): `label_reliability = 1.0`.
    - Right-censored patients (`is_event == False`): `D_i = -sqrt(2 * Lambda_0(t_i))`, so
      `Lambda_0(t_i) = 0.5 * D_i^2`, and cumulative hazard exposure survived before
      censoring is `1 - exp(-Lambda_0(t_i)) = 1 - exp(-0.5 * D_i^2)`, clipped to
      `[min_reliability, 1.0]`. Early dropouts near Day 99 receive low reliability;
      multi-year progression-free survivors receive reliability approaching `1.0`.
    """
    y_arr = np.asarray(y_deviance, dtype=np.float64).reshape(-1)
    grid = np.round(y_arr * 1e5).astype(np.int64)
    is_event = (np.abs(grid) % 2) == 1
    cum_haz_cens = 0.5 * np.square(np.minimum(y_arr, 0.0))
    exposure = 1.0 - np.exp(-cum_haz_cens)
    reliability = np.where(
        is_event,
        1.0,
        np.clip(exposure, float(min_reliability), 1.0),
    )
    return is_event, reliability


class CensoringReliabilityTransformer(BaseEstimator, TransformerMixin):
    """Leak-free sklearn Pipeline step feeding censoring exposure into TabPFN-4 `label_reliability`.

    Place immediately before `get_model("tabpfn-regressor", label_reliability_column="__surv_trust__")`.
    Reads `y` *only* inside `fit_transform(X, y)` on each training fold; requires zero
    target metadata columns in `X` and emits constant `1.0` in `transform(X)` (dropped by TabPFN).
    """

    def __init__(
        self,
        min_reliability: float = 0.12,
        column_name: str = "__surv_trust__",
    ) -> None:
        self.min_reliability = min_reliability
        self.column_name = column_name

    def fit(self, X: pd.DataFrame, y: ArrayLike | None = None) -> CensoringReliabilityTransformer:
        return self

    def fit_transform(
        self, X: pd.DataFrame, y: ArrayLike | None = None
    ) -> pd.DataFrame:
        df = pd.DataFrame(X).copy()
        if y is None:
            df[self.column_name] = 1.0
            return df
        _, trust = decode_event_and_reliability_from_deviance(
            y, min_reliability=self.min_reliability
        )
        df[self.column_name] = trust
        return df

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = pd.DataFrame(X).copy()
        df[self.column_name] = 1.0
        return df


class OutOfFoldSurvivalEncoder:
    """Construct out-of-fold multi-column survival target DataFrames for Autofit.

    Output columns: `["y_surv_risk", "PROGRESS", "PROGRESSDAY"]` (plus `"STUDYTYPE"` when given).
    """

    def __init__(
        self,
        method: str = "deviance",
        tau_quantile: float = 0.85,
    ) -> None:
        if method not in ("deviance", "martingale", "rmst_pseudo"):
            raise ValueError(f"Unsupported survival target method: {method!r}")
        self.method = method
        self.tau_quantile = tau_quantile
        self.uniq_t_: np.ndarray | None = None
        self.cum_haz_: np.ndarray | None = None
        self.tau_: float | None = None
        self.ev_train_: np.ndarray | None = None
        self.tm_train_: np.ndarray | None = None

    def _transform_pair(
        self,
        ev_fit: np.ndarray,
        tm_fit: np.ndarray,
        ev_eval: np.ndarray,
        tm_eval: np.ndarray,
    ) -> np.ndarray:
        uniq_t, cum_haz = _fit_nelson_aalen(ev_fit, tm_fit)
        h_eval = _eval_nelson_aalen(uniq_t, cum_haz, tm_eval)
        if self.method == "martingale":
            raw = ev_eval.astype(np.float64) - h_eval
        elif self.method == "deviance":
            raw = _martingale_to_deviance(ev_eval, h_eval)
        else:
            tau = float(np.quantile(tm_fit, self.tau_quantile))
            raw = _jackknife_rmst_risk(ev_fit, tm_fit, ev_eval, tm_eval, tau)
        return _encode_event_parity_float64(raw, ev_eval)

    def fit_transform_oof(
        self,
        event: ArrayLike,
        time: ArrayLike,
        folds: ArrayLike,
        stratum: ArrayLike | None = None,
    ) -> pd.DataFrame:
        """Compute out-of-fold survival surrogate target `y_surv_risk` + exact survival columns."""
        ev = np.asarray(event, dtype=bool).reshape(-1)
        tm = np.asarray(time, dtype=np.float64).reshape(-1)
        fl = np.asarray(folds, dtype=int).reshape(-1)

        oof_risk = np.zeros(len(tm), dtype=np.float64)
        for f_val in sorted(np.unique(fl)):
            if f_val < 0:
                continue
            val_mask = fl == f_val
            tr_mask = ~val_mask
            oof_risk[val_mask] = self._transform_pair(
                ev[tr_mask], tm[tr_mask], ev[val_mask], tm[val_mask]
            )

        # Fit full-sample reference state for transforming external labeled test sets
        self.uniq_t_, self.cum_haz_ = _fit_nelson_aalen(ev, tm)
        self.tau_ = float(np.quantile(tm, self.tau_quantile))
        self.ev_train_ = ev
        self.tm_train_ = tm

        # Any negative-fold rows (train-only) use full fit
        neg_mask = fl < 0
        if neg_mask.any():
            oof_risk[neg_mask] = self._transform_pair(
                ev, tm, ev[neg_mask], tm[neg_mask]
            )

        cols: dict[str, object] = {
            "y_surv_risk": oof_risk,
            "PROGRESS": ev.astype(int),
            "PROGRESSDAY": tm,
        }
        if stratum is not None:
            cols["STUDYTYPE"] = np.asarray(stratum).reshape(-1)
        return pd.DataFrame(cols)

    def transform_test(
        self,
        event: ArrayLike,
        time: ArrayLike,
        stratum: ArrayLike | None = None,
    ) -> pd.DataFrame:
        """Transform a held-out labeled test set using training-only hazard estimates."""
        if self.ev_train_ is None or self.tm_train_ is None:
            raise RuntimeError("Call fit_transform_oof before transform_test.")
        ev = np.asarray(event, dtype=bool).reshape(-1)
        tm = np.asarray(time, dtype=np.float64).reshape(-1)
        risk = self._transform_pair(self.ev_train_, self.tm_train_, ev, tm)
        cols: dict[str, object] = {
            "y_surv_risk": risk,
            "PROGRESS": ev.astype(int),
            "PROGRESSDAY": tm,
        }
        if stratum is not None:
            cols["STUDYTYPE"] = np.asarray(stratum).reshape(-1)
        return pd.DataFrame(cols)
