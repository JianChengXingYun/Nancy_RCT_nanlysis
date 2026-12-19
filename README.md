# Nancy RCT: Statistical Analysis Code and Results

**Short-Term Effects of a Psychological Counseling Chatbot on Self-Reported Depressive and Anxiety Symptoms Among Chinese Adults: A Four-Arm Randomized Controlled Trial**

This repository contains the statistical analysis code and reported aggregate results accompanying the manuscript. It covers the primary intention-to-treat analyses, multiple imputation, sensitivity analyses, clinical change, secondary outcomes, engagement, and safety summaries.

## Repository Overview

```text
Nancy-RCT/
├── data/                       # Restricted input files (not distributed)
├── analysis/
│   ├── manager/                # Analysis workflow
│   │   └── run_analysis.py
│   ├── methods/                # Statistical methods
│   │   ├── primary_analysis.py
│   │   ├── mice_reference_a.py
│   │   ├── mice_updated.py
│   │   ├── baseline_sensitivity.py
│   │   ├── lmm_fit.py
│   │   ├── lmm_pool.py
│   │   ├── endpoint_sensitivity.py
│   │   ├── mnar_sensitivity.py
│   │   ├── secondary_exploratory.py
│   │   ├── clinical_change.py
│   │   ├── panas_quality.py
│   │   └── data_safety.py
│   ├── utils/                  # Data reading and path configuration
│   └── results/                # Reported results and local outputs
├── figures/                    # Results figures and local figures
├── README.md
├── requirements.txt
└── .gitignore
```

## Data Availability

Participant-level data and platform logs are not included. See [data/README.md](data/README.md) for the authorized input files. The internal label `ChatGPT` refers to the GPT-5.4 condition.

## Step 1: Installation

```bash
python -m pip install -r requirements.txt
```

## Step 2: Running the Analyses

From the repository root, run:

```bash
python -m analysis.manager.run_analysis --stage all
```

To run a specific component, replace `all` with `primary`, `imputation`, `sensitivity`, `secondary`, `quality`, or `safety`. Imputation-dependent analyses require the completed imputation datasets. Use `--dry-run` to preview commands.

Generated outputs are written to `analysis/results/` and `figures/`. The `manuscript/` subdirectories preserve the reported results separately. Local paths can be configured in `analysis/utils/paths.py` or through the corresponding `NANCY_*` environment variables.

## Results

### Primary Intention-to-Treat Analysis

Baseline-adjusted T2 differences (Nancy minus comparator; 501 randomized participants). Holm correction across six primary contrasts. Negative differences favor Nancy; Cohen d is reported as a magnitude.

| Outcome | Comparison | Adjusted difference | 95% CI | Holm-adjusted P | Cohen d |
| --- | --- | --- | --- | --- | --- |
| PHQ-9 | Nancy vs GPT-5.4 | −2.05 | −3.33 to −0.76 | .004 | 0.42 |
| PHQ-9 | Nancy vs E-book | −6.34 | −7.71 to −4.97 | &lt;.001 | 1.19 |
| PHQ-9 | Nancy vs WLC | −3.12 | −4.38 to −1.85 | &lt;.001 | 0.64 |
| GAD-7 | Nancy vs GPT-5.4 | −1.36 | −2.59 to −0.13 | .030 | 0.30 |
| GAD-7 | Nancy vs E-book | −3.71 | −4.95 to −2.48 | &lt;.001 | 0.82 |
| GAD-7 | Nancy vs WLC | −2.10 | −3.34 to −0.85 | .003 | 0.48 |

### Mean Symptom Changes

| Outcome | Nancy | GPT-5.4 | E-book | WLC | Overall test | P value |
| --- | --- | --- | --- | --- | --- | --- |
| PHQ-9, imputed mean change | −6.16 | −2.82 | +1.10 | −1.54 | Wald χ²(3)=85.18 | &lt;.001 |
| GAD-7, imputed mean change | −5.23 | −2.65 | −0.28 | −1.57 | Wald χ²(3)=35.35 | &lt;.001 |

### Complete Results

- [Main manuscript tables (1–9)](analysis/results/manuscript/main_tables.md)
- [Supplementary tables (S1–S5)](analysis/results/manuscript/supplementary_tables.md)
- [Additional reported results and sensitivity analyses](analysis/results/manuscript/additional_results.md)
- [All results and CSV files](analysis/results/manuscript/README.md)

### Results Figures

![PHQ-9 ITT and PP changes](figures/manuscript/figure_05_phq9.png)

![GAD-7 ITT and PP changes](figures/manuscript/figure_06_gad7.png)

[All main and supplementary results figures](figures/README.md).

## Citation

Please cite the accompanying manuscript when using this code.

## Reproducibility Note

The original primary ITT analysis is retained separately from the updated MICE analyses. Selected reconstructed modules have been checked against saved results. The full workflow has not been rerun end-to-end; original SPSS randomization syntax, questionnaire-linkage history, full PP moderator and final BLRI scoring provenance, and manual safety adjudication are not included.
