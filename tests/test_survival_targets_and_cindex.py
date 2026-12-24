"""Unit tests for O(N log N) Harrell's C-index, Stratified C-index, and zero-leakage survival targets."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from lifelines.utils import concordance_index as lifelines_cindex

from survfit_pfn.metrics import autofit_cindex_metric
from survfit_pfn.metrics.cindex import (
    harrell_cindex,
    stratified_harrell_cindex,
    uno_ipcw_cindex,
)
from survfit_pfn.survival.targets import (
    CensoringReliabilityTransformer,
    OutOfFoldSurvivalEncoder,
    decode_event_and_reliability_from_deviance,
    make_stratified_survival_folds,
)


def test_harrell_cindex_matches_lifelines_to_1e12_including_ties() -> None:
    """Verify Fenwick-tree O(N log N) C-index matches `lifelines` across ties and censoring."""
    rng = np.random.default_rng(42)
    for n in (25, 200, 1146):
        # Include exact ties in both times and predicted risk scores
        times = rng.choice(np.linspace(100, 1200, 45), size=n, replace=True)
        events = rng.integers(0, 2, size=n).astype(bool)
        risk = np.round(rng.normal(0, 1, size=n), 1)

        ours = harrell_cindex(events, times, risk)
        # lifelines expects predicted survival time (higher = longer survival), so pass -risk
        ref = lifelines_cindex(times, -risk, events)
        assert np.isclose(ours, ref, atol=1e-12), f"Mismatch at n={n}: {ours} vs {ref}"


def test_autofit_metric_file_speed_and_stratification() -> None:
    """Autofit requires metric evaluation well below 100ms (`POSTPROCESS_SECONDS = 0.1`)."""
    rng = np.random.default_rng(11)
    n = 2500
    latent = rng.normal(0, 1, size=n)
    times = 100.0 + 500.0 * np.exp(-0.5 * latent)
    events = (rng.uniform(0, 1, size=n) < 0.55).astype(int)
    study = np.where(np.arange(n) < 800, 1, 2)

    y_df = pd.DataFrame(
        {
            "y_surv_risk": latent,
            "PROGRESS": events,
            "PROGRESSDAY": times,
            "STUDYTYPE": study,
        }
    )
    preds = 0.7 * latent + rng.normal(0, 0.4, size=n)

    t0 = time.perf_counter()
    c_val = autofit_cindex_metric.score(y_df, preds)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    expected = stratified_harrell_cindex(events, times, preds, stratum=study)
    assert np.isclose(c_val, expected, atol=1e-12)
    assert c_val > 0.70
    assert elapsed_ms < 25.0, f"Too slow for Autofit greedy ensemble: {elapsed_ms:.2f}ms"


def test_deviance_risk_ordering_and_fold_safe_censoring_reliability() -> None:
    """Verify clinical patient risk ordering and zero-X-column reliability recovery."""
    # 4 canonical patients + background cohort
    rng = np.random.default_rng(99)
    bg_times = rng.uniform(110.0, 1800.0, size=200)
    bg_events = (rng.uniform(0, 1, size=200) < 0.55).astype(int)

    # Prepend 4 landmark patients into fold 0
    # 0: Rapid event Day 120; 1: Late event Day 1100; 2: Early censored Day 120; 3: Long survivor Day 1800
    p_times = np.concatenate([[120.0, 1100.0, 120.0, 1800.0], bg_times])
    p_events = np.concatenate([[1, 1, 0, 0], bg_events])
    folds = make_stratified_survival_folds(p_events, p_times, n_splits=5, random_state=0)
    folds[:4] = 0

    enc = OutOfFoldSurvivalEncoder(method="deviance")
    y_oof = enc.fit_transform_oof(p_events, p_times, folds)
    r = y_oof["y_surv_risk"].to_numpy()

    # Strict clinical risk monotonicity:
    # Rapid event (Day 120) > Late event (Day 1100) > Early dropout (Day 120) > Long survivor (Day 1800)
    assert r[0] > r[1] > r[2] > r[3]

    # Verify CensoringReliabilityTransformer recovers exact event parity & exposure weights from y alone
    X_dummy = pd.DataFrame({"age": np.linspace(40, 75, len(p_times))})
    step = CensoringReliabilityTransformer(min_reliability=0.12)
    Xt_train = step.fit_transform(X_dummy, y_oof["y_surv_risk"])
    trust = Xt_train["__surv_trust__"].to_numpy()

    assert trust[0] == 1.0  # Rapid event -> full reliability
    assert trust[1] == 1.0  # Late event -> full reliability
    assert 0.12 <= trust[2] < 0.25  # Early Day-120 censoring -> low reliability
    assert trust[3] > 0.70  # Day-1800 progression-free -> high reliability

    # At validation/test time, transform(X) needs NO y and emits constant 1.0
    Xt_val = step.transform(X_dummy.iloc[:10])
    assert np.all(Xt_val["__surv_trust__"] == 1.0)

    # Verify Uno IPCW C-index also runs cleanly
    uno = uno_ipcw_cindex(p_events[4:], p_times[4:], p_events[:50], p_times[:50], r[:50])
    assert 0.5 < uno <= 1.0
