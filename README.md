# Nancy RCT: Statistical Analysis Code

**Short-Term Effects of a Psychological Counseling Chatbot on Self-Reported Depressive and Anxiety Symptoms Among Chinese Adults: A Four-Arm Randomized Controlled Trial**

Analysis code accompanying the manuscript. The original primary ITT specification is retained; the updated imputation and sensitivity analyses are provided separately. `ChatGPT` is the internal data label for the GPT-5.4 condition.

## Installation

```bash
python -m pip install -r requirements.txt
```

## Analysis

Place the authorized input files in `data/` (see below), then run from the repository root.

```bash
python analysis/primary_analysis.py
python analysis/primary_analysis.py --gad-mismatch-as-missing --out outputs/gad_sensitivity
python analysis/mice_reference_a.py
python analysis/mice_updated.py
python analysis/baseline_sensitivity.py --task ols
python analysis/lmm_fit.py --start 1 --end 50
python analysis/lmm_pool.py
python analysis/secondary_exploratory.py
python analysis/clinical_change.py
python analysis/panas_quality.py
python analysis/endpoint_sensitivity.py
python analysis/mnar_sensitivity.py
python analysis/data_safety.py
```

## Data availability

Participant-level trial data and platform logs are not distributed in this repository. The scripts retain the source workbook field names. For authorized local use, supply the archived primary workbook as `primary_trial_data.xlsx`, the revised trial workbook as `trial_data.xlsx`, the PANAS quality-control workbook as `panas_trial_data.xlsx`, platform exports as `chat_usage.csv` and `ebook_usage.csv`, and safety exports as `alerts_all.xlsx` and `alerts_reviewed.xlsx`. Generated outputs are written to `outputs/`. Set `NANCY_DATA_DIR`, `NANCY_OUTPUT_DIR` or `NANCY_MI_DIR` to use separate local directories.

The secondary/exploratory, clinical-change testing, aggregate safety and updated MNAR modules incorporate result-checked reproductions where an independent original source script was unavailable. The repository has not been rerun end-to-end; it does not include the original SPSS randomization syntax, questionnaire-linkage history, complete PP moderator or final BLRI scoring provenance, or manual safety adjudication.

