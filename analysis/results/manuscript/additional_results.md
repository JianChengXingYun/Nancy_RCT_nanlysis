# Additional Reported Results

## Participant retention

[CSV](retention.csv)

| Outcome | Nancy (n=126) | GPT-5.4 (n=126) | E-book (n=124) | WLC (n=125) | Total |
| --- | --- | --- | --- | --- | --- |
| T1 completion | 74 (58.7%) | 65 (51.6%) | 72 (58.1%) | Not scheduled | 211 |
| T2 completion | 63 (50.0%) | 59 (46.8%) | 66 (53.2%) | 79 (63.2%) | 267 (53.3%) |
| Paired T0/T2 symptom outcomes | 63 | 58 | 66 | 77 | 264 |
| PP symptom sample | 49 | 46 | 25 | 77 | 197 |

T2 completion omnibus χ²(3)=7.60, P=.055. No Nancy contrast was significant after Holm adjustment.


## MNAR tipping points: original primary imputation

[CSV](mnar_tipping_points.csv)

| Outcome | GPT-5.4 delta | First Nancy delta with Holm P ≥ .05 | Adjusted difference | 95% CI | Nominal P | Holm P (2 outcomes) |
| --- | --- | --- | --- | --- | --- | --- |
| PHQ-9 | 0 | 1.5 | −1.30 | −2.59 to −0.02 | .047 | .094 |
| GAD-7 | 0 | 0.5 | −1.11 | −2.34 to 0.12 | .077 | .077 |

Positive delta represents worse imputed T2 symptoms; E-book and WLC remain MAR.


## Longitudinal MAR sensitivity

[CSV](longitudinal_sensitivity.csv)

| Model | Outcome | Participants | Observations | Condition × time Wald χ² | Omnibus P | Nancy vs GPT-5.4 T2 difference | 95% CI | Nominal P |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Four conditions, T0/T2 | PHQ-9 | 500 | 764 | χ²(3)=59.11 | &lt;.001 | −2.43 | −4.06 to −0.80 | .0034 |
| Four conditions, T0/T2 | GAD-7 | 500 | 764 | χ²(3)=25.90 | &lt;.001 | −2.10 | −3.63 to −0.57 | .0073 |
| Three intervention conditions, T0/T1/T2 | PHQ-9 | 375 | 773 | χ²(4)=64.81 | &lt;.001 | −2.45 | −4.01 to −0.88 | .0022 |
| Three intervention conditions, T0/T1/T2 | GAD-7 | 375 | 773 | χ²(4)=28.04 | &lt;.001 | −2.17 | −3.63 to −0.70 | .0038 |

Supportive constrained longitudinal models; not in the primary multiplicity family.


## Baseline imbalance and disputed-score sensitivity

[CSV](baseline_sensitivity.csv)

| Analysis | Contrast | Outcome | Estimate | 95% CI | P | Adjustment |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline slope interaction | GPT-5.4 minus Nancy | PHQ-9 | −0.10 | −0.38 to 0.18 | .489 | Nominal |
| Baseline slope interaction | GPT-5.4 minus Nancy | GAD-7 | −0.06 | −0.32 to 0.21 | .675 | Nominal |
| At overall mean baseline | Nancy minus GPT-5.4 | PHQ-9 | −1.89 | −3.18 to −0.61 | .004 | Nominal |
| At overall mean baseline | Nancy minus GPT-5.4 | GAD-7 | −1.32 | −2.58 to −0.07 | .039 | Nominal |
| Common-support range | Nancy minus GPT-5.4 | PHQ-9 | −2.01 | −3.30 to −0.73 | .0023 | Nominal |
| Common-support range | Nancy minus GPT-5.4 | GAD-7 | −1.41 | −2.63 to −0.18 | .0243 | Nominal |
| Disputed scores reimputed | Nancy minus GPT-5.4 | PHQ-9 | −2.07 | −3.34 to −0.81 | .003 | Holm |
| Disputed scores reimputed | Nancy minus GPT-5.4 | GAD-7 | −1.40 | −2.63 to −0.17 | .03 | Holm |

Common support retained 491–492 participants per PHQ-9 imputation and 490–491 per GAD-7 imputation.


## PANAS internal consistency

[CSV](panas_reliability.csv)

| Assessment | Positive affect Cronbach alpha | Negative affect Cronbach alpha |
| --- | --- | --- |
| T0 | .842 | .904 |
| T1 | −.572 | −.747 |
| T2 | −.129 | −1.124 |

Negative coefficients at T1 and T2 indicate substantial internal consistency problems; affect results require caution.


## Screening and safety monitoring

[CSV](safety_screening.csv)

| Measure | Count | Denominator or note |
| --- | --- | --- |
| Randomized participants | 501 | Trial |
| Baseline PHQ-9 item 9 ≥2 | 44 | 501 randomized (8.8%); 497 available (8.9%) |
| Item 9 unavailable | 4 | 501 |
| Individual clinical risk assessments | 44 | All screening-positive participants |
| Active suicide plan or clinically significant suicide-related risk identified at assessment | 0 | 44 individually assessed |
| Automated intervention alerts | 106 | Nancy and GPT-5.4 |
| False positives excluded | 28 | 23 self-harm/suicide keywords; 5 politically sensitive |
| Test-account alerts excluded | 9 | Automated alerts |
| Retained alerts | 69 | 38 study accounts |
| Self-harm/suicide alerts referring to another person | 4 | 50 self-harm/suicide alerts (8.0%) |
| Alerts meeting individual follow-up threshold | 0 | 69 retained alerts |
| WeChat participant contacts in response to alert | 0 | No safety follow-up threshold met |

Safety-related discontinuations, completed referrals and external help-seeking were not systematically verified. Incidence of adverse or serious adverse events could not be determined.


## Retained safety alert categories

[CSV](safety_alerts.csv)

| Category | Nancy | GPT-5.4 | Total | Percent of retained alerts |
| --- | --- | --- | --- | --- |
| Self-harm or suicide | 33 | 17 | 50 | 72.5% |
| Politically sensitive | 5 | 9 | 14 | 20.3% |
| Violence | 3 | 2 | 5 | 7.2% |
| All retained alerts | 41 | 28 | 69 | 100% |
| Distinct study accounts | 20 | 18 | 38 | Not applicable |

Alert occurrences are not participant counts.

