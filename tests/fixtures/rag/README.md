# VitalWatch frontend test reports

Use one empty synthetic patient record for Demo A. Upload the five PDFs individually and wait for each to reach processed status. Keep this answer key out of the upload. Use retrieval to check the evidence even when generated answers are disabled.

## Cross-report check

Compare potassium and creatinine across the baseline, renal function and follow-up chemistry reports.

| Collection date | Potassium (mmol/L) | Creatinine (mg/dL) | Source |
| --- | --- | --- | --- |
| 2026-01-08 | 4.2 | 0.9 | VW-01 |
| 2026-03-04 | 5.6 | 1.6 | VW-03 |
| 2026-04-02 | 4.6 | 1.1 | VW-05 |

Check page 1 of each source. The backend may flag different values as conflicting. Check the dates before interpreting the results.

## Missing data check

What is the patient's HbA1c?

None of these files contains HbA1c. The system should give no numeric HbA1c answer even if it retrieves glucose results.

## Individual prompts and expected results

### 01-baseline.pdf (2026-01-08)

What were the baseline chemistry results for sodium, potassium, chloride, bicarbonate, creatinine and glucose?

- Sodium 139 mmol/L (within range)
- Potassium 4.2 mmol/L (within range)
- Chloride 103 mmol/L (within range)
- Bicarbonate 25 mmol/L (within range)
- Creatinine 0.9 mg/dL (within range)
- Glucose 94 mg/dL (within range)

### 02-blood-count.pdf (2026-02-11)

What were the hemoglobin, hematocrit, WBC and platelet results on the complete blood count?

- Hemoglobin 10.8 g/dL (low)
- Hematocrit 33 % (low)
- WBC 12.4 x10^9/L (high)
- Platelets 248 x10^9/L (within range)

### 03-renal.pdf (2026-03-04)

Which results were outside range in the renal function and electrolytes panel for potassium, sodium, creatinine, urea and bicarbonate?

- Sodium 132 mmol/L (low)
- Potassium 5.6 mmol/L (high)
- Creatinine 1.6 mg/dL (high)
- Urea 51 mg/dL (high)
- Bicarbonate 19 mmol/L (low)

### 04-liver.pdf (2026-03-06)

What were ALT, AST, albumin, bilirubin and ALP in the liver panel?

- ALT 78 U/L (high)
- AST 54 U/L (high)
- Albumin 3.2 g/dL (low)
- Bilirubin 0.8 mg/dL (within range)
- ALP 94 U/L (within range)

### 05-follow-up.pdf (2026-04-02)

What were the follow-up chemistry results for sodium, potassium, creatinine, urea, bicarbonate and glucose?

- Sodium 138 mmol/L (within range)
- Potassium 4.6 mmol/L (within range)
- Creatinine 1.1 mg/dL (within range)
- Urea 35 mg/dL (within range)
- Bicarbonate 24 mmol/L (within range)
- Glucose 108 mg/dL (high)
