# Dashboard Editions

[Open v2](https://network-intrusion-monitor.streamlit.app/) |
[Open v1](https://network-intrusion-original.streamlit.app/) |
[Documentation index](README.md)

Both interactive editions use NSL-KDD. The separate
[CIC-IDS2017 baseline](cicids2017_baseline.md) is an offline research study, not
a third deployed prediction edition. App edition numbers and evaluation
protocol numbers describe different things.

## Compare Capabilities

| Capability | v1: Original | v2: Current |
|---|---|---|
| Models | Original HistGradientBoosting pipelines | Validation-selected LightGBM pipelines |
| Binary decision | Original `predict()` policy | Frozen validation-selected cutoff; optional session override |
| Inputs | Ten original examples; downloadable comparison CSV | Examples, full manual input and bounded CSV batches |
| Explanations | Class-score charts and connection features | Global SHAP importance and local waterfalls |
| Evidence | Historical notebook results | Evaluation-v3 metrics, class support, threshold curves and KDDTest-21 |
| Hosted log workspace | Session-local synthetic traffic with original rules | Synthetic traffic or bounded uploads, filters and IP display masking |

The original candidates were selected using official test scores. The current
models use training-data validation, but the historical test had already been
inspected. Edition differences are not a controlled causal estimate of model
improvement or independent evidence of production effectiveness.

## Same-Input Comparison

1. Download `original_demo_connections.csv` from v1.
2. Open v2, choose **CSV upload** on the connection page and upload that file.
3. Compare predictions and scores for the same rows, using v2's frozen threshold
   for its published policy.

The file contains exactly 41 predictors and all ten original examples, without
labels or difficulty. These are demonstration rows, not an accuracy sample.
They include normal, DoS, Probe and R2L examples but no U2R example. Session
threshold overrides do not alter the benchmark tables.

## Original Edition

The original source is on
[`legacy/nsl-kdd`](https://github.com/gokul-debugger/network-intrusion-detection-system/tree/legacy/nsl-kdd).
The hosted adapter uses byte-for-byte copies of the original pipelines, their
original `predict()` methods and tested class order. Its recorded dependencies
are an export-verified runtime, not a reconstruction of the historical training
environment.

The hosted UI removes server-path selection and shared log appends. Its log
demo uses reserved documentation IP ranges and the original rule scoring.
It does not automatically monitor a real website. The source-only historical
`app/app.py` instead requires notebook-generated artifacts and supports local
access-log paths; it is not the public deployment entrypoint.

### Historical Screenshots

These screenshots show the original local v1 interface, not the current v2 app.

![Original v1 NSL-KDD demo showing binary and attack-category predictions](https://github.com/user-attachments/assets/41b18b36-14cc-4eee-b7db-e9009e70d0c1)

![Original v1 web-log monitor showing request volume, HTTP patterns and rule scores](https://github.com/user-attachments/assets/f2fbe271-5406-4eb9-86c8-0b18ac4fc770)

## Run the Original-Model Demo

Use a separate activated Python 3.12 environment to avoid dependency conflicts
with v2. From the repository root:

```bash
python -m pip install -r app/legacy/requirements.txt
python -m streamlit run app/legacy/app.py
```

The reference bundle is included; notebooks and a simulator are not required.
For historical notebook execution and its original results, see the
[research guide](research.md#historical-notebooks).

## Deployment Configuration

| Setting | v1 | v2 |
|---|---|---|
| Repository | `gokul-debugger/network-intrusion-detection-system` | Same repository |
| Hosting ref | `feature/modern-upgrade` | `feature/modern-upgrade` |
| Entrypoint | `app/legacy/app.py` | `app/modern_app.py` |
| Python | 3.12 | 3.12 |
| Requirements | `app/legacy/requirements.txt` | `app/requirements.txt` |
| Bundle | `dashboard_assets/legacy_v1/` | `dashboard_assets/reference_v1/` |

The stable source on `main`, archived original source and deployment ref have
distinct roles. Advancing a deployment ref can update running apps; documentation
or study updates do not require changing that ref. Each entrypoint uses its own
bundle and dependencies. Both inherit the root Streamlit request protections
and require no application secrets.

The original bundle exporter is a maintainer operation for trusted local models:

```bash
python -B scripts/export_legacy_dashboard_bundle.py --trust-local-models
```

It refuses an existing destination and is not needed to install the demo.
Neither app trains on startup. Dataset attribution and model-loading boundaries
are documented in the [application guide](dashboard.md#attribution).
