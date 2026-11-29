# Two Dashboard Editions

The upgraded reference release is the default on `main`. The existing hosted
apps track `feature/modern-upgrade`, synchronized with the same tested release,
using separate entrypoints and frozen model bundles. The
original source stays preserved on `legacy/nsl-kdd`; the hosted legacy adapter
adds safe cloud startup without modifying that branch's application or models.

| Streamlit setting | Original-model demo | Upgraded reference dashboard |
|---|---|---|
| Repository | `gokul-debugger/network-intrusion-detection-system` | Same repository |
| Hosting branch | `feature/modern-upgrade` | `feature/modern-upgrade` |
| Main file | `app/legacy/app.py` | `app/modern_app.py` |
| Python | 3.12 | 3.12 |
| Dependencies | `app/legacy/requirements.txt` | `app/requirements.txt` |
| Model bundle | `dashboard_assets/legacy_v1/` | `dashboard_assets/reference_v1/` |
| Live URL | <https://network-intrusion-original.streamlit.app/> | <https://network-intrusion-monitor.streamlit.app/> |

These are separate existing public deployments. Do not replace one edition's
entrypoint or model bundle with the other. No secrets are required.
Streamlit Cloud finds the requirements
beside each entrypoint; both apps retain the root XSRF/CORS protections.
Do not delete or rename their hosting branch. Changing a deployed app's GitHub
coordinates requires recreating the deployment; it is not necessary to promote
the source and README to `main`. Future release updates should be tested before
advancing the hosting branch to the reviewed `main` release.

## What Is Preserved

The original code is still available on `legacy/nsl-kdd`, including the original
`app/app.py`. Its notebook models, results, raw data, and notebook outputs are not
modified or regenerated. The hosted adapter uses byte-for-byte copies of the
original HistGradientBoosting pipelines and calls their original `predict`
methods. Class order and all ten reference predictions are checked by tests.
The recorded dependency versions are the export-verified runtime, not a recovered
historical training environment. Predictions are model outputs, not calibrated
real-world probabilities of maliciousness.

The cloud adapter is not an identical copy of the original local UI: it removes
visitor-controlled server file paths and shared log appends. Its traffic tab uses
bounded session-local synthetic requests from reserved documentation IP ranges,
with the original rule scores. It does not watch a real website automatically.
The original local app and simulator are unchanged. It has no upload or remote
model-loading controls. Checksums verify trusted repository release files; they
do not make arbitrary pickle files safe to load.

The copy exporter requires explicit trust and refuses to replace an existing
bundle:

```bash
python -B scripts/export_legacy_dashboard_bundle.py --trust-local-models
```

The bundle is already committed; running that command is not a deployment step.
The newer dashboard uses its separate v3 LightGBM release, threshold and SHAP
artifacts. Neither app trains models at startup or changes saved evidence.

## Same-Input Comparison

1. Download `original_demo_connections.csv` from the original-model demo.
2. Open the upgraded dashboard, select **CSV upload**, and upload that file.
3. Compare the same connection rows and class scores. The file contains all ten
   original examples and exactly the 41 predictors, without labels or difficulty.
4. Keep the upgrade's frozen threshold selected when comparing its published
   policy. A session threshold override changes individual decisions, not frozen
   benchmark results.

These ten rows are demonstration inputs, not an accuracy sample. They contain
normal, DoS, Probe and R2L examples but no U2R example. Model differences or a
correct example do not establish generalization. Original test-set selection,
prior test inspection, feature overlaps, rare-class weakness, and benchmark age
must remain visible alongside the model results.

Both editions use NSL-KDD. The upgraded reference app is not the planned
CIC-IDS2017/UNSW-NB15 edition and is not a production IDS.
Dataset attribution and source-paper references are in [the dashboard notes](dashboard.md#attribution-and-limits).
