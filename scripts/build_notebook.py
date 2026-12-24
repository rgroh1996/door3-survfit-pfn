"""Build and execute `demo.ipynb` walking through SurvFit-PFN's architecture, benchmarks, and post-training triage."""

from __future__ import annotations

from pathlib import Path

import nbclient
import nbformat

ROOT = Path(__file__).resolve().parents[1]


def build_notebook() -> Path:
    nb = nbformat.v4.new_notebook()
    nb["metadata"]["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }

    cells = [
        nbformat.v4.new_markdown_cell(
            "# SurvFit-PFN: Unlocking `Autofit` & `TabPFN-4` for Right-Censored Multi-Table Survival\n\n"
            "**Advent of TabPFN-4 · Door 03 (`Impress the Grandmaster`)**\n\n"
            "Autofit takes a classification or regression target. Survival data has two target columns, `(event, time)`, and many rows are censored. This notebook shows how SurvFit-PFN handles that.\n\n"
            "This executed notebook walks through:\n"
            "- **Fixes for three weaknesses in `PriorLabs/autofit` (`v0.1.3`)**: leading-zero clinical code preservation + multi-column `score_csv` support in `session/scoring.py`, scale-invariant ECDF rank-space ensembling, and immediate `_budget.json` session halting on `UsageLimitReached` in `core/evaluate.py`.\n"
            "- **Out-of-Fold Deviance Risk + TabPFN-4 `label_reliability` Censoring Exposure** across single- and 9-table cohorts.\n"
            "- **Steering under a simulated `STUDYTYPE=2 -> 1` domain shift** (unsteered `n_*` visit-count shortcut trap vs. clinical longitudinal steering).\n"
            "- **Post-training Day-99 triage API** (demo model, simulated patients)."
        ),
        nbformat.v4.new_code_cell(
            "import json\n"
            "from pathlib import Path\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "from IPython.display import Image, display\n\n"
            "from survfit_pfn.metrics.cindex import harrell_cindex, stratified_harrell_cindex\n"
            "from survfit_pfn.survival.targets import (\n"
            "    CensoringReliabilityTransformer,\n"
            "    OutOfFoldSurvivalEncoder,\n"
            "    make_stratified_survival_folds,\n"
            ")\n"
            "from survfit_pfn.triage import create_triage_app, load_triage_engine_from_disk\n"
            "from fastapi.testclient import TestClient\n\n"
            "results = json.loads(Path('outputs/benchmark_results.json').read_text())\n"
            "print('Loaded live TabPFN-4 + Autofit benchmark results (agent:', results['agent_model'], ')')"
        ),
        nbformat.v4.new_markdown_cell(
            "## 1. Mathematical Demo: Out-of-Fold Deviance Survival Risk & Censoring `label_reliability`\n"
            "Observe how `OutOfFoldSurvivalEncoder` orders four canonical Day-99 landmark breast cancer patients "
            "while `CensoringReliabilityTransformer` recovers exact `label_reliability` weights for `TabPFN-4` from `y` alone (**zero** target columns in `X`):"
        ),
        nbformat.v4.new_code_cell(
            "demo_patients = pd.DataFrame([\n"
            "    {'case': 'A: Rapid Progression (Day 120)',  'PROGRESS': 1, 'PROGRESSDAY': 120.0},\n"
            "    {'case': 'B: Late Progression (Day 1,100)', 'PROGRESS': 1, 'PROGRESSDAY': 1100.0},\n"
            "    {'case': 'C: Early Censored Dropout (Day 120)', 'PROGRESS': 0, 'PROGRESSDAY': 120.0},\n"
            "    {'case': 'D: Long Progression-Free Survivor (Day 1,800)', 'PROGRESS': 0, 'PROGRESSDAY': 1800.0},\n"
            "])\n"
            "rng = np.random.default_rng(42)\n"
            "bg_ev = rng.binomial(1, 0.53, size=300)\n"
            "bg_tm = rng.uniform(105.0, 1850.0, size=300)\n"
            "ev_all = np.concatenate([demo_patients['PROGRESS'].to_numpy(), bg_ev])\n"
            "tm_all = np.concatenate([demo_patients['PROGRESSDAY'].to_numpy(), bg_tm])\n"
            "folds = make_stratified_survival_folds(ev_all, tm_all, n_splits=5)\n"
            "folds[:4] = 0\n\n"
            "enc = OutOfFoldSurvivalEncoder(method='deviance')\n"
            "y_oof = enc.fit_transform_oof(ev_all, tm_all, folds)\n"
            "Xt = CensoringReliabilityTransformer(min_reliability=0.12).fit_transform(\n"
            "    pd.DataFrame({'age': np.full(len(ev_all), 58.0)}), y_oof['y_surv_risk']\n"
            ")\n"
            "demo_patients['OOF_Deviance_Risk (TabPFN-4 y)'] = y_oof['y_surv_risk'].iloc[:4].round(4).to_numpy()\n"
            "demo_patients['TabPFN-4 label_reliability'] = Xt['__surv_trust__'].iloc[:4].round(4).to_numpy()\n"
            "demo_patients"
        ),
        nbformat.v4.new_markdown_cell(
            "## 2. Study 1 — Real Published Breast Cancer Registry → Clinical Trial (`Rotterdam N=2,982 → GBSG2 N=686`)"
        ),
        nbformat.v4.new_code_cell(
            "s1_df = pd.DataFrame(results['study1_rotterdam_to_gbsg2']['models'])[\n"
            "    ['model_name', 'cv_cindex', 'test_stratified_cindex', 'test_trial_cindex', 'test_registry_cindex', 'test_uno_ipcw_cindex', 'wall_time_s']\n"
            "]\n"
            "s1_df"
        ),
        nbformat.v4.new_markdown_cell(
            "**Fairer baselines.** The non-Autofit models above also saw `regimen_code`, a column we built that means different things in the two cohorts. These are the classical models without it, as shown in the README:"
        ),
        nbformat.v4.new_code_cell(
            "pd.DataFrame(json.loads(Path('outputs/study1_fair_baselines.json').read_text()))"
        ),
        nbformat.v4.new_markdown_cell(
            "## 3. Study 2 — SIMULATED 9-Table Stress Test: Domain Steering & Offline Transpilation\nEvery patient here is generated by `build_cdisc_day99_multitable_cohort()`, including the visit-count trap and the drivers named in the steering notes. It shows the mechanism, not clinical evidence."
        ),
        nbformat.v4.new_code_cell(
            "s2_df = pd.DataFrame(results['study2_cdisc_9table']['models'])[\n"
            "    ['model_name', 'cv_cindex', 'test_stratified_cindex', 'test_trial_cindex', 'test_registry_cindex', 'test_uno_ipcw_cindex', 'wall_time_s']\n"
            "]\n"
            "s2_df"
        ),
        nbformat.v4.new_code_cell(
            "print('--- Unsteered 9-Table Autofit Experiments ---')\n"
            "display(pd.DataFrame(results['study2_cdisc_9table']['unsteered_experiments'])[['step', 'name', 'status', 'cv_cindex', 'cv_ensemble_linear', 'description']])\n\n"
            "print('--- Clinical-Steered 9-Table Autofit Experiments ---')\n"
            "display(pd.DataFrame(results['study2_cdisc_9table']['steered_experiments'])[['step', 'name', 'status', 'cv_cindex', 'cv_ensemble_linear', 'description']])"
        ),
        nbformat.v4.new_code_cell(
            "display(Image(filename='outputs/study1_transfer.png'))\n"
            "display(Image(filename='outputs/study2_shortcut.png'))\n"
            "display(Image(filename='outputs/triage_groups.png'))"
        ),
        nbformat.v4.new_markdown_cell(
            "## 4. Post-Training Job: Day-99 Triage API (demo model, simulated patients)\n"
            "Querying our FastAPI service (`POST /api/triage`) with **simulated** held-out patients and verifying `0.000000` sensitivity to `n_*` visit-schedule perturbations:"
        ),
        nbformat.v4.new_code_cell(
            "engine = load_triage_engine_from_disk('outputs/triage_engine.pkl')\n"
            "client = TestClient(create_triage_app(engine))\n"
            "triage_table = pd.DataFrame(client.get('/api/demo-triage').json()['patients'][:10])\n"
            "triage_table[['usubjid', 'risk_percentile', 'pfs_prob_day180', 'pfs_prob_day365', 'pfs_prob_day730', 'decision_tier', 'alert_raised', 'protocol_schedule_sensitivity']]"
        ),
    ]

    nb["cells"] = cells
    nb_path = ROOT / "demo.ipynb"
    with open(nb_path, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)

    client = nbclient.NotebookClient(
        nb,
        timeout=300,
        kernel_name="python3",
        resources={"metadata": {"path": str(ROOT)}},
    )
    client.execute()
    with open(nb_path, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)
    print(f"Built and executed notebook -> {nb_path}")
    return nb_path


if __name__ == "__main__":
    build_notebook()
