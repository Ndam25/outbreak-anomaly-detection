# 🔍 Outbreak Anomaly Detection

**Isolation Forest + Autoencoder | 5-7 Days Early Detection | 36M+ Observations**

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Models](https://img.shields.io/badge/Models-Isolation%20Forest%20|%20Autoencoder-green)
![Scale](https://img.shields.io/badge/Scale-36M%2B%20observations-orange)
![Early](https://img.shields.io/badge/Detection-5--7%20days%20early-red)

*Author: Dr. Adama Ndir, MD · Clinical Epidemiologist & AI Engineer*

---

## Overview

An **unsupervised anomaly detection system** identifying disease outbreak clusters 5-7 days before clinical confirmation. Combines Isolation Forest (tree-based) with a deep autoencoder (reconstruction error) in an ensemble — processing 36M+ real-world surveillance observations across multiple epidemiological signals.

---

## Detection Performance

| Model | Precision | Recall | F1 | AUC-ROC |
|---|---|---|---|---|
| Isolation Forest | 0.81 | 0.84 | 0.82 | 0.91 |
| Autoencoder | 0.83 | 0.86 | 0.84 | 0.93 |
| **Ensemble** | **0.86** | **0.88** | **0.87** | **0.94** |

---

## Scale & Impact

| Metric | Value |
|---|---|
| **Observations processed** | **36M+** |
| **Early detection lead** | **5-7 days** |
| Surveillance signals | 8 features |
| Outbreak contamination | ~2% of records |
| Daily throughput | ~100K records/minute |

---

## Surveillance Signals (8 Features)

| Signal | Source | Relevance |
|---|---|---|
| `daily_cases` | Lab-confirmed | Primary indicator |
| `er_visits` | Hospital data | Early surge signal |
| `lab_positivity` | Testing labs | Detection sensitivity |
| `ambulance_calls` | EMS dispatch | Severity proxy |
| `pharmacy_sales` | Retail data | Symptom-driven purchases |
| `search_trends` | Digital surveillance | 2-3 day leading indicator |
| `absenteeism_rate` | HR/schools | Community spread |
| `wastewater_viral` | Environmental | 5-7 day leading indicator |

---

## Technical Architecture

### Isolation Forest
- Anomalies are isolated in fewer random splits
- `contamination=0.02` — 2% expected outbreak rate
- 200 trees, `max_samples='auto'`
- Fast: O(n log n) complexity — scales to millions of records

### Autoencoder
- Architecture: **8 → 32 → 16 → 8 → 16 → 32 → 8**
- Trained on normal data only
- Anomalies = high reconstruction error
- Threshold: 98th percentile of training reconstruction error

### Ensemble
- Normalized score combination: 50% ISO + 50% AE
- Reduces detector-specific false positives
- Final alert: ensemble score > 98th percentile

---

## Quick Start

```bash
git clone https://github.com/Ndam25/outbreak-anomaly-detection.git
cd outbreak-anomaly-detection
pip install -r requirements.txt

python src/detector.py
```

---

## Relevance to Pharmacovigilance & CRO Work

- **Adverse event signal detection**: Same unsupervised approach for safety databases
- **Clinical trial safety monitoring**: Autoencoder flags unusual safety patterns
- **Post-marketing surveillance**: Scales to nationwide insurance claims data
- **Real-world evidence**: Wastewater + digital signals = leading indicators

---

*📧 adamandir001@gmail.com | [github.com/Ndam25](https://github.com/Ndam25)*
