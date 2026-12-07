# Latent world model versus gradient boosting for ICU outcome prediction

Code for the study "Evaluation of a latent world model against gradient boosting for predicting intensive care outcomes".

The repository contains code and the mapping tables that the code reads. It contains no patient-level data, no model predictions and no model weights. MIMIC-IV version 3.1 and eICU-CRD version 2.0 must be obtained from PhysioNet (https://physionet.org) under their credentialed data use agreements.

## Contents

| Folder | Content |
|---|---|
| `spec/` | List of the 183 extracted columns with units and plausible ranges (`columns.csv`), reference numbers used by the automatic checks, and the mapping tables from source items and strings to variables (`mappings/`) |
| `stage-10/audit/` | Audit queries run on the source databases before extraction (aggregate output only) |
| `stage-10/mappings/` | Scripts that build the mapping tables and the column list |
| `stage-10/extraction/` | Extraction pipeline (DuckDB, read-only access to the source databases) with its automatic checks and unit tests on synthetic data |
| `stage-10/independent_check/` | Independent re-computation of extracted values from the source databases |
| `stage-10/modeling_prep/` | Builds the modelling index (analysis population and data splits) |
| `environment/` | `pyproject.toml` and `uv.lock` (Python 3.12) |
| `modeling/` | Data preparation for modelling, outcome labels, models, tuning and training, the single test-set run, and all later analyses |
| `manuscript/scripts/` | Scripts that build the tables of the article and its Supplementary Information from the aggregate result tables |
| `manuscript/figures/` | Plotting code for the figures, one folder per figure (`code/plot.py`; shared style in `fig_style.py`) |

Folder names must be kept as they are: the scripts find each other through relative paths. The scripts write intermediate files and aggregate result tables to folders that are not part of this repository (for example `10_事后分析/表格/` under the repository root). The names of these folders and files, the column names of the result tables and the progress messages printed by the scripts are in Chinese.

## Order of use

1. **Environment.** In `environment/`, run `python3 -m uv sync`.
2. **Source databases.** Load MIMIC-IV v3.1 and eICU-CRD v2.0 into DuckDB files. The locations of the databases and of the patient-level output are set near the top of `stage-10/extraction/runtime.py`, `stage-10/audit/common.py` and the scripts in `stage-10/independent_check/`.
3. **Extraction.** `stage-10/extraction/run.py --db all`, then `stage-10/independent_check/run_all.sh`.
4. **Modelling index and outcome labels.** `stage-10/modeling_prep/build_modeling_index.py`, then `modeling/make_events.py`.
5. **Tuning and training.** `modeling/run_tune.sh` (validation data only), then `run_test.sh` once for the test sets.
6. **Further analyses.** `run_posthoc.sh`, `run_ext.sh`, `run_ext_dose.sh`, `run_roll.sh`, `run_fewshot.sh`, and `recal_eval.py`, `cf_eval.py`, `forecast_eval.py`, `leak_check.py`, `presub_checks.py`, `presub_apache.py`.
7. **Tables and figures.** The scripts in `manuscript/` read the aggregate result tables written by steps 5 and 6.

Steps 3 to 6 need the source databases. The extraction and checking scripts print aggregate counts only; counts below 10 are masked.

In `spec/mappings/eicu_io_paths.csv`, 70 urethral-catheter labels carried free text entered at the bedside between the device name and the device description, including personal names. This text has been replaced by a numbered placeholder (`[name removed NN]`). The extraction matches these paths exactly, so the 70 rows do not match the source database as distributed here; the complete table can be regenerated from the database with `stage-10/mappings/build_mappings.py`.

## Not included

The written extraction specification and the analysis plans are not part of this repository; they are available from the corresponding authors on reasonable request. Some acceptance checks of the extraction read a project file (`authorized_decisions.json`) that is likewise not included. Two scripts (`manuscript/scripts/make_extraction_tables.py` and the plotting code of Supplementary Fig. 12) also read the written specification and the extraction report, and therefore do not run from this repository alone.
