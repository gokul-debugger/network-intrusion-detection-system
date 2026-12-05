# Network Intrusion Detection System

An interactive NSL-KDD reference dashboard with validation-selected LightGBM
models, connection-level SHAP explanations, and a separate rule-based access-log
workspace. **Intrusion Detector v2 (Upgraded)** is the default on `main`;
a separate corrected CIC-IDS2017 research baseline is documented below and is
not deployed in either app. This is not a production IDS.

<p>
  <a href="https://network-intrusion-monitor.streamlit.app/"><img src="https://img.shields.io/badge/Intrusion_Detector-v2_Upgraded-167D8D?style=for-the-badge&logo=streamlit&logoColor=white" alt="Open Intrusion Detector v2 (Upgraded)"></a>
  <a href="https://network-intrusion-original.streamlit.app/"><img src="https://img.shields.io/badge/Intrusion_Detector-v1_Original-455A64?style=for-the-badge&logo=streamlit&logoColor=white" alt="Open Intrusion Detector v1 (Original)"></a>
  <a href="#versioned-evaluation"><img src="https://img.shields.io/badge/Evaluation-Protocols-2457A7?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="Read the versioned evaluation protocols"></a>
  <a href="#how-to-run"><img src="https://img.shields.io/badge/Setup-Getting_Started-455A64?style=for-the-badge&logo=python&logoColor=white" alt="Set up the project"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-8B6508?style=for-the-badge" alt="Read the MIT license"></a>
</p>

Try [Intrusion Detector v2 (Upgraded)](https://network-intrusion-monitor.streamlit.app/)
and [Intrusion Detector v1 (Original)](https://network-intrusion-original.streamlit.app/).
Both are live. The original source remains on `legacy/nsl-kdd`; the cloud-safe
legacy adapter preserves its models and predictions without exposing server files.

## Compare the Editions

| Capability | Intrusion Detector v1 (Original) | Intrusion Detector v2 (Upgraded) |
|---|---|---|
| Live app | [Open v1](https://network-intrusion-original.streamlit.app/) | [Open v2](https://network-intrusion-monitor.streamlit.app/) |
| Models | Original saved HistGradientBoosting pipelines | Validation-selected LightGBM pipelines |
| Binary decision | Original `predict` policy | Frozen validation-selected threshold, with a session-only override |
| Connection inputs | Ten original examples; downloadable comparison inputs | Examples, 41-feature manual input, bounded CSV batches |
| Explanations | Class score charts and connection features | Class scores, global SHAP and local waterfalls |
| Evidence | Historical notebook results | Versioned v3 metrics, confusion matrices, validation tradeoffs and KDDTest-21 |
| Hosted traffic view | Session-local synthetic demo, original rule scoring | Synthetic demo or bounded uploaded access logs, filters and IP masking |
| Dataset | NSL-KDD | NSL-KDD; CIC-IDS2017 remains a separate offline study |

**v1 and v2 name the app editions.** Both currently use NSL-KDD. The evaluation
v2/v3 references below name research protocols, not additional app editions.

The original candidates were compared and selected using test-set results; v3
selects candidates using training-data validation. These historical results are
not a controlled head-to-head experiment or evidence of production effectiveness.
The legacy source branch, notebook outputs, models and research results are not
changed by the cloud adapter. [Deployment details and same-input comparison](docs/dashboard_editions.md).

## v2 Reference Evidence

| Frozen evaluation v3 benchmark | Binary precision | Binary recall | Binary F1 | Multiclass macro-F1 |
|---|---:|---:|---:|---:|
| KDDTest+ | 96.87% | 68.68% | 80.38% | 57.47% |
| KDDTest-21 | 95.30% | 58.57% | 72.55% | 48.18% |

Both tasks selected LightGBM using training-data validation. The binary threshold
was frozen before benchmark scoring. KDDTest-21 is a dependent harder subset,
not external validation. Minority-category performance, prior test inspection,
benchmark age, and train/test feature overlaps remain limitations.
[Protocol and verification](docs/evaluation_v3_smoke_study.md).

## CIC-IDS2017 Research Baseline

The completed **CNS2022 corrected CIC-IDS2017** study uses 80 predictors,
temporal fit/validation/test partitions and dependency-group overlap purging.
Logistic Regression won the fixed validation comparison against a prior baseline
and two bounded LightGBM candidates. Its model and cutoff were frozen before
Friday test scoring. These results are not directly comparable with NSL-KDD.

| Archived Friday test measure | Row-based | Dependency-group-balanced |
|---|---:|---:|
| F1 | 94.70% | 93.43% |
| False-positive rate | 4.40% | 2.69% |
| Botnet binary detection recall | 0.00% | 0.00% |
| Portscan binary detection recall | 91.63% | 20.49% |

**Important gaps:** all 736 Botnet records were missed. Repeated scan records
inflate row-level Portscan performance, and DDoS dominates attack-containing
test groups. This is a retrospective attack-shift benchmark, not evidence of
reliable production detection. The known test results must not guide a new
claim of untouched holdout performance.

[Study, reference cutoff and limitations](docs/cicids2017_baseline.md) |
[Aggregate results and provenance](docs/cicids2017_baseline.json) |
[Verification-first runner](docs/cicids2017_binary.md).
This release contains research code and aggregate evidence, not raw captures,
row-level predictions or a trained CIC bundle. Corrected-data redistribution
permissions remain unresolved. Both live apps and the original edition are
unchanged; CTU experiments are excluded from this baseline.

## Intrusion Detector v2 (Upgraded)

- **Connections:** labelled examples, a complete manual form, bounded CSV batches,
  independent binary/category predictions, and a session-only threshold override.
- **Traffic logs:** immediate synthetic traffic or bounded in-memory uploads,
  masked IP display, request/error summaries, filters, and transparent rule scores.
- **Model evidence:** balanced metrics, per-class support, confusion matrices,
  validation tradeoffs, and frozen source provenance.
- **Explanations:** global importance and on-demand local SHAP waterfalls with
  explicit output units and checked reconstruction.

```bash
python -m pip install -r app/requirements.txt
streamlit run app/modern_app.py
```

The checked deployment bundle is included; visitors do not need to train models,
run notebooks, or start a simulator. No uploaded log is written to a shared
server file, and no server-path or model-upload controls are exposed.
[Deployment, privacy, and attribution](docs/dashboard.md).

## Editions

The [Intrusion Detector v1 source](https://github.com/gokul-debugger/network-intrusion-detection-system/tree/legacy/nsl-kdd)
is preserved separately from the
[Intrusion Detector v2 on main](https://github.com/gokul-debugger/network-intrusion-detection-system/tree/main).
Further changes are developed and tested on feature branches before promotion.
The current upgrade includes LightGBM, threshold tuning, harder-subset evaluation,
SHAP and the richer dashboard. The separate CIC-IDS2017 baseline is research-only;
it does not replace the NSL-KDD models or turn either app into a modern-data IDS.

## Project Goals

- Detect whether a network connection is normal or malicious
- Classify attack traffic into high-level categories: DoS, Probe, R2L, and U2R
- Compare classical machine learning models on the official NSL-KDD train/test split
- Explain important network traffic features
- Build a lightweight Streamlit interface for model demonstration
- Monitor Apache/Nginx-style web access logs for suspicious live traffic patterns

## Dataset

Dataset: NSL-KDD  
Recommended files:

```text
KDDTrain+.txt
KDDTest+.txt
KDDTrain+_20Percent.txt
KDDTest-21.txt
```

NSL-KDD is an improved version of KDD Cup 1999. It reduces many duplicate records and is widely used as a learning benchmark for intrusion detection.

The dataset has 41 network connection features plus:

- attack label
- difficulty score

This project maps detailed attack labels into five categories:

| Category | Meaning |
|---|---|
| normal | Legitimate network traffic |
| dos | Denial-of-service attacks |
| probe | Scanning and probing attacks |
| r2l | Remote-to-local attacks |
| u2r | User-to-root attacks |

## Project Structure

```text
network-intrusion-detection-system/
├── Dataset/
│   ├── raw/
│   └── cleaned/
├── Models/
├── app/
│   ├── app.py                 # Original v1 local-only app
│   ├── modern_app.py          # Intrusion Detector v2
│   ├── legacy/app.py          # Cloud-safe v1 demo
│   └── pages/
├── dashboard_assets/          # Separate frozen release bundles
├── notebooks/
│   ├── 01_data_understanding_eda.ipynb
│   ├── 02_preprocessing_feature_engineering.ipynb
│   ├── 03_binary_intrusion_detection.ipynb
│   ├── 04_multiclass_attack_classification.ipynb
│   └── 05_explainability_and_app_prep.ipynb
├── reports/
├── scripts/
├── src/
├── requirements.txt
└── README.md
```

## Notebook Workflow

Run notebooks in order:

1. `01_data_understanding_eda.ipynb`
   - loads NSL-KDD files
   - checks train/test shapes
   - analyzes binary and multiclass attack distributions
   - identifies attack types that appear only in the test set

2. `02_preprocessing_feature_engineering.ipynb`
   - validates missing values and duplicate rows
   - saves cleaned train/test CSV files
   - documents numeric and categorical feature groups

3. `03_binary_intrusion_detection.ipynb`
   - trains binary classifiers
   - compares Logistic Regression, Random Forest, and HistGradientBoosting
   - saves the best binary intrusion model

4. `04_multiclass_attack_classification.ipynb`
   - trains attack category classifiers
   - compares multiclass Random Forest and HistGradientBoosting models
   - saves the best multiclass attack model

5. `05_explainability_and_app_prep.ipynb`
   - exports feature importance
   - saves example network connections for demo testing
   - prepares deployment summary files

## Why This Project

This project adds a cybersecurity and anomaly detection dimension to a data science portfolio. It also highlights important applied ML concerns:

- imbalanced labels
- categorical network protocol features
- official train/test split generalization
- unseen attack types in testing
- binary detection vs multiclass attack diagnosis
- model explainability for security monitoring

## Model Results

These tables preserve the historical notebook results. They are not results from
the separately versioned v2 workflow described below.

### Binary Intrusion Detection

The binary task predicts whether a connection is normal or malicious.

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| HistGradientBoosting | 79.73% | 96.87% | 66.54% | 78.89% | 96.07% |
| Random Forest | 77.75% | 96.84% | 62.97% | 76.32% | 96.23% |
| Logistic Regression | 75.47% | 91.70% | 62.58% | 74.39% | 79.09% |

HistGradientBoosting achieved the best F1 score, while Random Forest produced a slightly higher ROC-AUC. The chosen binary model prioritizes a strong balance between precision and recall.

### Multiclass Attack Classification

The multiclass task predicts the attack category: `normal`, `dos`, `probe`, `r2l`, or `u2r`.

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| HistGradientBoosting | 78.14% | 55.98% | 75.29% |
| Random Forest | 73.44% | 47.51% | 68.70% |

The lower macro F1 reflects the difficulty of rare categories such as R2L and U2R. This is an important security-learning point: overall accuracy can hide weak performance on minority attack types.

## Versioned Evaluation

The original notebooks and their saved outputs remain available as the historical
workflow. They compared candidates on the official test file and selected their
saved models from those scores; those results should not be described as an
independent model-selection holdout.

The separate [v2 evaluation workflow](docs/evaluation_v2.md) selects models using
group-aware validation inside the official training data, refits the selected
models, then reports retrospective official-test results. It never replaces the
existing demo models, reports, or notebook outputs.

V2 retains the project's existing attack-category mapping in `src/config.py` for
comparability. Taxonomy changes require a separate versioned review; improving
the selection protocol does not establish independent validation or better test performance.

```bash
python -m pip install -r requirements-evaluation.txt
python scripts/evaluate_models_v2.py
python -B -m pytest tests -p no:cacheprovider
```

New studies are written once to ignored `runs/` directories. The original app
and original-model demo retain their notebook models. The upgraded dashboard
loads its separately frozen v3 bundle; running an experiment does not replace it.

### Upgrade Study

The opt-in [v3 workflow](docs/evaluation_v3.md) adds LightGBM candidates,
validation-selected binary thresholds, and exact-membership checks before
evaluating `KDDTest-21`. It saves a separate study and never changes the original
demo or its default models. The harder test file is a dependent subset, not
independent validation. See the [upgrade and deployment roadmap](docs/upgrade_roadmap.md)
for staged explainability, dashboard, packaging, and modern-dataset work.

```bash
python -m pip install -r requirements-upgrade.txt
python scripts/evaluate_models_v3.py --lightgbm --hard-test Dataset/raw/KDDTest-21.txt
```

### Explain the Selected Models

The separate [SHAP workflow](docs/explainability.md) explains the exact selected
models in a trusted completed v3 study. It exports per-class feature importance,
local waterfall plots, contribution arrays, and reconstruction diagnostics.
Background rows come only from the recorded training input. Output units and
class order are explicit; explanations are not causal evidence or new performance
scores. No original model, evaluation package, notebook, or dashboard default changes.

```bash
python -m pip install -r requirements-explainability.txt
python -B scripts/explain_models.py --trust-local-models
```

Use that flag only for model files you trust: joblib loading can execute code.
Exports go to a new ignored run directory, not into the original study or demo.
The upgraded dashboard also exposes bounded, on-demand explanations.
See the [verified example figures and check results](docs/explainability_check.md).

## How to Run

Create and activate a virtual environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r app/requirements.txt
streamlit run app/modern_app.py
```

The committed release bundle makes the default dashboard runnable without
training or a separate traffic simulator. To run the cloud-safe original-model
demo locally instead:

```bash
python -m pip install -r app/legacy/requirements.txt
streamlit run app/legacy/app.py
```

### Notebook Research Workflow

Install the research dependencies and start Jupyter to rerun the historical
notebook workflow, rather than launching either frozen dashboard:

```bash
pip install -r requirements.txt
jupyter notebook
```

Run notebooks in order from `01` to `05`.

## Intrusion Detector v1 (Original)

The original local-only app remains available after running the notebooks and
saving models. Its server-path controls are not exposed in either public app:

```bash
streamlit run app/app.py
```

The app has two tabs:

1. `NSL-KDD Model Demo`
   - loads the saved binary and multiclass models
   - lets you select example network connections
   - shows normal/attack and attack-category predictions

<img width="1512" height="982" alt="Legacy NSL-KDD dashboard showing binary and attack-category predictions" src="https://github.com/user-attachments/assets/41b18b36-14cc-4eee-b7db-e9009e70d0c1" />

2. `Live Web Traffic Monitor`
   - reads Apache/Nginx-style access logs
   - shows request volume, top IPs, error rate, suspicious paths, and high-risk requests
   - uses transparent rule-based anomaly scoring for live traffic monitoring

<img width="1512" height="982" alt="Legacy web-log monitor showing request volume, status patterns, and rule-based risk summaries" src="https://github.com/user-attachments/assets/f2fbe271-5406-4eb9-86c8-0b18ac4fc770" />

To generate demo traffic for the live dashboard, run this in a second terminal:

```bash
python scripts/simulate_web_traffic.py
```

This appends simulated access-log rows to:

```text
reports/live_access.log
```

The dashboard can also read a real access log if you provide the file path.

## Limitations

NSL-KDD is useful for learning, but it is not modern production network traffic. A real intrusion detection system would require newer datasets, live flow extraction, security-domain validation, and ongoing monitoring for concept drift.

The web traffic monitor is intentionally log-based rather than packet-capture-based. This keeps the project safe, reproducible, and portfolio-friendly. It is not a replacement for enterprise security tools.

## Upgrade Roadmap

- [x] Add optional LightGBM candidates to the v3 reference workflow
- [x] Add separate, verified SHAP explainability exports
- [x] Evaluate the frozen choices on the dependent `KDDTest-21` subset
- [x] Add validation-only threshold tuning for binary detection
- [x] Build a richer, deployment-safe reference Streamlit dashboard
- [x] Publish and verify separate original-model and upgraded Streamlit apps
- [x] Complete a separate corrected CIC-IDS2017 offline baseline with group-aware evaluation
- [ ] Independently validate newer-data detection gaps before any dashboard promotion
- [ ] Package the local dashboard for installation through PyPI

The dashboard entries concern the NSL-KDD reference workflow; the CIC-IDS2017
entry concerns a separate offline study. Neither means a modern-data app is
finished or the original branch has been replaced.
See the [staged roadmap](docs/upgrade_roadmap.md).

## Author

Gokul  
GitHub: [gokul-debugger](https://github.com/gokul-debugger)
