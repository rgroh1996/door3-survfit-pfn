# SurvFit-PFN: teaching Autofit to answer "how soon?"

**Advent of TabPFN-4 · Door 03, Track B** · [Demo notebook](demo.ipynb) · [Autofit patch](patches/priorlabs_autofit_fixes.patch)

Doctors often need to know not only *whether* a cancer will progress, but *how soon*. Autofit v0.1.3 can't learn this directly. It predicts one target, but here there are two: what happened, and when.

There is a second problem. Many patients leave a study before anything happens. We only know they were fine *so far*. This is called **censoring**, and treating these patients as "healthy" or "progressed" gives wrong answers.

**SurvFit-PFN closes this gap**, using Autofit's Python interface:

```mermaid
flowchart LR
    A["Patient data<br/>event + time"] --> B["SurvFit<br/>one fair risk target"]
    B --> C["Autofit + TabPFN-4<br/>finds good features"]
    C --> D["Offline export<br/>no cloud needed"]
    D --> E["Triage service<br/>raises alerts"]
```

> **How to read the scores:** the C-index says how well a model ranks patients by risk. 0.5 is guessing, 1.0 is perfect.

## Result 1: it works on real patients

We trained on 2,218 patients from a Dutch tumour registry (Rotterdam). We tested on 740 other registry patients and on 670 patients from a separate clinical trial (GBSG2).

![Test scores of seven models on real patients. SurvFit with Autofit is highest at 0.684, followed by XGBoost at 0.678.](outputs/study1_transfer.png)

**Read this with care.** The lead over XGBoost is small (0.006). It comes from one data split, without a confidence interval. Cross-validation alone would not have picked this model.

<details>
<summary>All scores, and what the hollow dots mean</summary>

| Model | Cross-validation | Test average | Trial | Registry |
| :--- | ---: | ---: | ---: | ---: |
| **SurvFit + Autofit** | 0.6836 | **0.6842** | **0.6875** | **0.6808** |
| XGBoost (AFT) | 0.6816 | 0.6778 | 0.6807 | 0.6749 |
| SurvFit + TabPFN-4, no Autofit * | **0.6873** | 0.6744 | 0.6698 | 0.6790 |
| XGBoost (Cox) | 0.6799 | 0.6723 | 0.6738 | 0.6709 |
| TabPFN-4, event only * | 0.6834 | 0.6692 | 0.6652 | 0.6733 |
| TabPFN-4, time only * | 0.6829 | 0.6620 | 0.6461 | 0.6780 |
| Cox regression | 0.6630 | 0.6531 | 0.6537 | 0.6525 |

\* Hollow dots. These models also saw `regimen_code`, a treatment code we built. It means different things in the two datasets, which hurt all four classical models we tested. We removed it for Autofit and for the classical models, but did not rerun these three. So we can't say how much of the lead over them comes from Autofit.

[Autofit report](outputs/reports/autofit-report-rotterdam_gbsg2_clinical.html)

</details>

## Result 2: good notes beat a false clue

We built **simulated** patients with a trap. In the registry, sicker patients have more visits. In the trial, they don't. A model that counts visits looks good at first, then fails on the trial.

![Two Autofit runs on simulated patients. Both score 0.70 in cross-validation. On the new trial, the run with domain notes scores 0.676 and the run without scores 0.646.](outputs/study2_shortcut.png)

**Cross-validation did not reveal the trap. Our domain notes did.** They named the trap and the useful signals, so this shows that Autofit follows good advice, not that it finds the trap alone.

<details>
<summary>All scores</summary>

| Model | Cross-validation | Test average | Trial | Registry | Runs offline |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **Autofit, with notes** | 0.6990 | **0.7046** | **0.6760** | 0.7332 | |
| Offline export of that model | 0.6885 | 0.6926 | 0.6725 | 0.7128 | ✓ |
| Autofit, without notes | **0.7007** | 0.6899 | 0.6462 | 0.7337 | |
| Cox regression, all columns | 0.6961 | 0.6730 | 0.6397 | 0.7064 | ✓ |
| Cox regression, no visit counts | 0.6854 | 0.6693 | 0.6680 | 0.6705 | ✓ |
| XGBoost (Cox), all columns | 0.6853 | 0.6624 | 0.6279 | 0.6969 | ✓ |
| XGBoost (Cox), no visit counts | 0.6725 | 0.6513 | 0.6620 | 0.6406 | ✓ |
| TabPFN-4, main table only | 0.6934 | 0.5890 | 0.4272 | **0.7508** | |

Autofit reports: [with notes](outputs/reports/autofit-report-cdisc9_clinical_steered.html), [without notes](outputs/reports/autofit-report-cdisc9_unsteered.html)

</details>

## The tool: a triage service

The exported model runs on its own, without the cloud or Claude Code. It estimates each patient's risk and raises an alert for the top 20%.

![Triage page listing simulated patients with their risk, a coloured decision tier and a suggested action.](outputs/triage_app.png)

**Demo only.** The model is trained on simulated patients. It is not for clinical use.

<details>
<summary>Do the alerts pick the right patients?</summary>

On simulated trial patients, the alert group progresses much earlier than the others.

![Share of simulated patients without progression over 36 months. The alert group falls fastest, then medium risk, then lower risk.](outputs/triage_groups.png)

</details>

## Three Autofit weaknesses we found

| Problem | What happens | Status |
| :--- | :--- | :--- |
| Leading zeros get lost | The code `"001"` becomes the number 1 and no longer matches the training data | Fixed in our [patch](patches/priorlabs_autofit_fixes.patch) |
| An empty API quota doesn't stop the run | The agent keeps writing experiments that can't run | Fixed in our [patch](patches/priorlabs_autofit_fixes.patch) |
| Blending ignores scale | Models with large numbers dominate the ensemble | Our [rank blender](src/survfit_pfn/survival/autofit_fixes.py) avoids it; little effect in our real runs |

Each one has a [test that reproduces it](tests/test_autofit_upstream_bugs.py).

## Try it

You need [`uv`](https://docs.astral.sh/uv/), but no API key:

```bash
uv sync --python 3.12 --extra dev
uv run survfit-triage --port 8099     # then open http://127.0.0.1:8099
uv run pytest
```

<details>
<summary>Rebuild the figures, the notebook and the scores</summary>

```bash
uv run python scripts/run_fair_baselines.py   # classical models in Result 1
uv run python scripts/render_visuals.py
uv run python scripts/build_notebook.py
```

`scripts/run_benchmarks.py` repeats the live Autofit runs. Delete `outputs/study1_cache.json` first to include Result 1. It needs a TabPFN token and Claude access, and it sends the training data to the TabPFN API. **Never use it with personal or restricted data.**

</details>

<details>
<summary>How it works inside</summary>

- **[Target](src/survfit_pfn/survival/targets.py):** each patient gets one number, a *deviance residual*. It is high for early progression and low for a long time without it. It is computed across folds to limit leakage. A small dependence remains; on a separate dataset it changed the C-index by less than 0.001.
- **[Metric](src/survfit_pfn/metrics/cindex.py):** a fast C-index that matches the `lifelines` package.
- **Trust weights:** patients who left early count less, through TabPFN-4's `label_reliability_column`. This barely helped (+0.0006 in Result 1).
- **Offline export:** keeps Autofit's features and trains open-source models on the true labels, never on TabPFN's predictions.

</details>

## Data

- **Rotterdam** ([file](data/public/rotterdam.csv)): public research data, also in the R `survival` package (Royston and Altman, 2013).
- **GBSG2:** public trial data from the `lifelines` package.
- **Result 2 and the triage demo:** simulated by [our code](src/survfit_pfn/data/oncology_cohorts.py). No real patients.
