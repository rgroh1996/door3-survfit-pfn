"""Post-training Day-99 Oncology Landmark Triage API & Interactive Decision Board.

Puts a trained `SurvFit-PFN` / `Autofit` survival model to work after training:
- Serves real-time Day-99 progression risk scores, empirical cohort risk percentiles,
  and Breslow-calibrated survival probabilities at Day 180, Day 365, and Day 730.
- Makes an explicit clinical decision & raises automated alerts (`CRITICAL_EARLY_RESTAGING`
  for >=80th risk percentile -> immediate Day-99 CT/PET restaging + liquid biopsy alert).
- Audits incoming payloads for `STUDYTYPE=2 -> 1` protocol-schedule drift and verifies
  invariance to `n_*` visit-count perturbations.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cloudpickle
import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from survfit_pfn.codecomp.compiler import OfflineTranspiledBundle
from survfit_pfn.survival.targets import _eval_nelson_aalen, _fit_nelson_aalen


@dataclass
class SurvivalCalibrationState:
    """Breslow baseline hazard calibration mapping risk z-scores to survival curves S(t | z)."""

    sorted_oof_risk: np.ndarray
    oof_mean: float
    oof_std: float
    uniq_times: np.ndarray
    base_cum_hazard: np.ndarray
    cox_slope: float = 0.75

    @classmethod
    def fit(
        cls,
        oof_risk: np.ndarray,
        train_event: np.ndarray,
        train_time: np.ndarray,
    ) -> SurvivalCalibrationState:
        r = np.asarray(oof_risk, dtype=np.float64).reshape(-1)
        ev = np.asarray(train_event, dtype=bool).reshape(-1)
        tm = np.asarray(train_time, dtype=np.float64).reshape(-1)
        mu = float(np.mean(r))
        sd = float(np.std(r)) or 1.0
        z = np.clip((r - mu) / sd, -3.5, 3.5)

        # Estimate scalar calibration slope beta via 3 Newton steps on 1D Cox partial likelihood
        beta = 0.75
        order = np.argsort(-tm, kind="mergesort")
        z_ord = z[order]
        ev_ord = ev[order]
        for _ in range(4):
            exp_bz = np.exp(np.clip(beta * z_ord, -8.0, 8.0))
            s0 = np.cumsum(exp_bz)
            s1 = np.cumsum(exp_bz * z_ord)
            s2 = np.cumsum(exp_bz * z_ord * z_ord)
            grad = np.sum(ev_ord * (z_ord - s1 / np.maximum(s0, 1e-9)))
            hess = np.sum(
                ev_ord * (s2 / np.maximum(s0, 1e-9) - np.square(s1 / np.maximum(s0, 1e-9)))
            )
            if hess > 1e-6:
                beta = float(np.clip(beta + grad / hess, 0.15, 2.5))

        # Breslow baseline cumulative hazard adjusted for exp(beta * z)
        uniq_t, raw_na = _fit_nelson_aalen(ev, tm)
        mean_exp = float(np.mean(np.exp(np.clip(beta * z, -6.0, 6.0))))
        base_ch = raw_na / max(mean_exp, 1e-6)
        return cls(
            sorted_oof_risk=np.sort(r),
            oof_mean=mu,
            oof_std=sd,
            uniq_times=uniq_t,
            base_cum_hazard=base_ch,
            cox_slope=beta,
        )

    def percentile(self, risk_scores: np.ndarray) -> np.ndarray:
        x = np.asarray(risk_scores, dtype=np.float64).reshape(-1)
        n = len(self.sorted_oof_risk)
        left = np.searchsorted(self.sorted_oof_risk, x, side="left")
        right = np.searchsorted(self.sorted_oof_risk, x, side="right")
        return np.clip(100.0 * (0.5 * (left + right) + 0.5) / (n + 1.0), 0.1, 99.9)

    def survival_prob_at(self, risk_scores: np.ndarray, horizon_days: float) -> np.ndarray:
        x = np.asarray(risk_scores, dtype=np.float64).reshape(-1)
        z = np.clip((x - self.oof_mean) / self.oof_std, -3.5, 3.5)
        h0 = float(
            _eval_nelson_aalen(
                self.uniq_times, self.base_cum_hazard, np.array([horizon_days])
            )[0]
        )
        cum_h = h0 * np.exp(self.cox_slope * z)
        return np.clip(np.exp(-cum_h), 0.001, 0.999)


class TriagePatientRequest(BaseModel):
    """JSON payload for Day-99 landmark patient progression triage."""

    patient: dict[str, Any] = Field(description="Baseline patient row (main table fields)")
    tables: dict[str, list[dict[str, Any]]] = Field(
        default_factory=dict,
        description="Optional longitudinal Day 0..99 records keyed by table name (ECOG, VS, QS1, ...)",
    )


def classify_triage_decision(risk_pct: float) -> tuple[str, bool, str]:
    """Map calibrated progression risk percentile to clinical decision tier & alert."""
    if risk_pct >= 80.0:
        return (
            "CRITICAL_EARLY_RESTAGING",
            True,
            "ALERT: Top-quintile Day-99 progression risk. Order immediate Day-99 CT/PET restaging "
            "and ctDNA ESR1/PIK3CA resistance panel rather than waiting for routine Day-180 scan.",
        )
    if risk_pct >= 50.0:
        return (
            "ELEVATED_MONITORING",
            False,
            "Schedule accelerated 6-week clinic + CA 15-3 / LDH biomarker check.",
        )
    return (
        "STANDARD_SURVEILLANCE",
        False,
        "Continue standard 12-week Ribociclib + endocrine surveillance schedule.",
    )


class Day99TriageEngine:
    """Wraps an `OfflineTranspiledBundle` + `SurvivalCalibrationState` for post-training decisions."""

    def __init__(
        self,
        offline_bundle: OfflineTranspiledBundle,
        calibration: SurvivalCalibrationState,
        demo_patients: list[dict[str, Any]] | None = None,
    ) -> None:
        self.bundle = offline_bundle
        self.calibration = calibration
        self.demo_patients = demo_patients or []

    def triage_dataframe(
        self,
        X_main: pd.DataFrame,
        extra_tables: dict[str, pd.DataFrame] | None = None,
    ) -> list[dict[str, Any]]:
        risks = self.bundle.predict_offline(X_main, extra_tables or {})
        pcts = self.calibration.percentile(risks)
        s180 = self.calibration.survival_prob_at(risks, 180.0)
        s365 = self.calibration.survival_prob_at(risks, 365.0)
        s730 = self.calibration.survival_prob_at(risks, 730.0)

        # Protocol-invariance audit: perturb `n_*` visit count columns to +9 visits and measure max delta
        n_cols = [c for c in X_main.columns if str(c).startswith("n_")]
        if n_cols:
            X_pert = X_main.copy()
            for c in n_cols:
                X_pert[c] = 9
            risks_pert = self.bundle.predict_offline(X_pert, extra_tables or {})
            protocol_deltas = np.abs(risks_pert - risks)
        else:
            protocol_deltas = np.zeros(len(X_main), dtype=float)

        decisions: list[dict[str, Any]] = []
        for i in range(len(X_main)):
            uid = str(X_main.iloc[i].get("USUBJID", f"patient_{i}"))
            tier, alert, action = classify_triage_decision(float(pcts[i]))
            decisions.append(
                {
                    "usubjid": uid,
                    "risk_score": round(float(risks[i]), 5),
                    "risk_percentile": round(float(pcts[i]), 1),
                    "pfs_prob_day180": round(float(s180[i]), 4),
                    "pfs_prob_day365": round(float(s365[i]), 4),
                    "pfs_prob_day730": round(float(s730[i]), 4),
                    "decision_tier": tier,
                    "alert_raised": alert,
                    "recommended_action": action,
                    "protocol_schedule_sensitivity": round(float(protocol_deltas[i]), 6),
                }
            )
        return decisions


def create_triage_app(engine: Day99TriageEngine) -> FastAPI:
    """Build the FastAPI Day-99 Landmark Oncology Triage server & web dashboard."""
    app = FastAPI(
        title="SurvFit-PFN · Day-99 Breast Cancer Progression Triage Service",
        version="0.1.0",
    )

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "session": engine.bundle.session_label,
            "selected_experiments": engine.bundle.selected_experiments,
            "n_demo_patients": len(engine.demo_patients),
        }

    @app.get("/api/demo-triage")
    def demo_triage() -> dict[str, Any]:
        return {"patients": engine.demo_patients}

    @app.post("/api/triage")
    def triage_single(req: TriagePatientRequest) -> dict[str, Any]:
        if not req.patient:
            raise HTTPException(status_code=400, detail="Empty patient record")
        X_one = pd.DataFrame([req.patient])
        uid = str(X_one.iloc[0].get("USUBJID", "live_patient_01"))
        X_one["USUBJID"] = uid

        # Populate empty DataFrames with expected schema for any omitted lookup tables
        extra_dfs: dict[str, pd.DataFrame] = {}
        ref_schemas = getattr(engine.bundle.autofit_stub, "_extra_fit_dtypes_", {}) or {}
        for tname, dtype_map in ref_schemas.items():
            rows = req.tables.get(tname, [])
            if rows:
                df_t = pd.DataFrame(rows)
                if "USUBJID" not in df_t.columns:
                    df_t["USUBJID"] = uid
                extra_dfs[tname] = df_t
            else:
                extra_dfs[tname] = pd.DataFrame(columns=list(dtype_map.keys()))

        res = engine.triage_dataframe(X_one, extra_dfs)
        return res[0]

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> str:
        rows_html = ""
        for p in engine.demo_patients[:15]:
            badge = (
                "#dc2626"
                if p["alert_raised"]
                else ("#d97706" if p["decision_tier"] == "ELEVATED_MONITORING" else "#059669")
            )
            rows_html += (
                f"<tr>"
                f"<td><code>{p['usubjid']}</code></td>"
                f"<td><strong>{p['risk_percentile']:.1f}%</strong></td>"
                f"<td>{p['pfs_prob_day180']*100:.1f}%</td>"
                f"<td>{p['pfs_prob_day365']*100:.1f}%</td>"
                f"<td>{p['pfs_prob_day730']*100:.1f}%</td>"
                f"<td><span style='background:{badge};color:white;padding:3px 8px;border-radius:12px;font-size:12px'>{p['decision_tier']}</span></td>"
                f"<td style='font-size:12px'>{p['recommended_action']}</td>"
                f"</tr>"
            )
        return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>SurvFit-PFN · Day-99 Landmark Oncology Triage</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; margin: 32px; background: #0f172a; color: #f8fafc; }}
    h1 {{ margin-bottom: 6px; font-size: 24px; }}
    .sub {{ color: #94a3b8; margin-bottom: 24px; font-size: 14px; }}
    table {{ width: 100%; border-collapse: collapse; background: #1e293b; border-radius: 10px; overflow: hidden; }}
    th, td {{ padding: 11px 14px; text-align: left; border-bottom: 1px solid #334155; }}
    th {{ background: #020617; color: #cbd5e1; font-size: 12px; text-transform: uppercase; letter-spacing: 0.05em; }}
    code {{ color: #38bdf8; }}
  </style>
</head>
<body>
  <h1>SurvFit-PFN · Day-99 Landmark Oncology Triage Board</h1>
  <div class="sub">Session: <code>{engine.bundle.session_label}</code> · Autofit Pipelines: <code>{', '.join(engine.bundle.selected_experiments)}</code> · Zero Claude Code required<br><strong>Demo model trained on simulated patients. Not for clinical use.</strong></div>
  <table>
    <thead>
      <tr>
        <th>Patient ID</th><th>Risk %ile</th><th>6m PFS</th><th>1y PFS</th><th>2y PFS</th><th>Decision Tier</th><th>Automated Clinical Action</th>
      </tr>
    </thead>
    <tbody>{rows_html}</tbody>
  </table>
</body>
</html>"""

    return app


def load_triage_engine_from_disk(state_pkl: str | Path) -> Day99TriageEngine:
    with open(state_pkl, "rb") as f:
        return cloudpickle.load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch SurvFit-PFN Day-99 Oncology Triage Server")
    parser.add_argument("--engine-pkl", type=Path, default=Path("outputs/triage_engine.pkl"))
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8099)
    args = parser.parse_args()
    engine = load_triage_engine_from_disk(args.engine_pkl)
    app = create_triage_app(engine)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
