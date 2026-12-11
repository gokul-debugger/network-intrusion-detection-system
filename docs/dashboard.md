# Application Guide

[Open Intrusion Detector v2](https://network-intrusion-monitor.streamlit.app/) |
[Documentation index](README.md)

Network Intrusion Monitor's current app combines NSL-KDD connection scoring, SHAP
explanations, benchmark evidence and independent web-log inspection. Its
LightGBM pipelines and decision policy come from evaluation protocol v3.
The corrected CIC-IDS2017 study has its own [research workflow](cicids2017_baseline.md);
it is not an input mode supported by this app.

## Connections

Choose a labelled reference example, enter a connection manually, or upload a
CSV containing exactly the 41 NSL-KDD predictors. The download template supplies
the expected columns. CSV column order may vary; duplicate or extra columns,
including target labels and difficulty, are rejected.

The binary model predicts normal versus attack. An independent category model
predicts `normal`, `dos`, `probe`, `r2l` or `u2r`. Disagreements are shown rather
than forcing the two outputs to agree. Unseen categorical values are disclosed
and encoded using the fitted pipeline's unknown-category policy.

The default binary threshold is `0.16900582783750193`, selected on training-data
validation. The decision-policy panel offers a session-only override. This
changes the current prediction, not the published metrics or model weights.
Class scores are not calibrated probabilities of real-world maliciousness.

## Explanations

Global importance shows the recorded mean absolute grouped SHAP contributions.
Local waterfalls explain one selected output, using a declared training
background. Binary LightGBM explanations use attack log-odds; multiclass
explanations use raw class margins, not probability points.

The feature contributions and baseline reconstruct the selected model output
within checked numerical tolerances. They describe the model's computation,
not causal effects or confirmation of an attack. Visitor-specific explanation
results have a session cache limited to four entries.
[Explanation methods](explainability.md) | [Recorded verification](explainability_check.md).

## Model Evidence

The evidence page contains class support, precision/recall/F1, confusion
matrices, validation threshold tradeoffs and model/data provenance. The full
test and KDDTest-21 views use the same frozen models and policy.

KDDTest-21 is a dependent harder subset. Prior test inspection, overlapping
feature vectors, benchmark age and limited R2L/U2R detection prevent treating
these results as independent production validation.
[NSL-KDD benchmark results](evaluation_v3_smoke_study.md).

## Traffic Logs

Synthetic traffic is available immediately. Uploaded common/combined
Apache/Nginx-style logs can be filtered by suspicious paths, HTTP errors and
minimum rule score. IP display masking is enabled by default; unique-address
counts are computed before display masking.

Scores are transparent sums of conditions such as suspicious paths and error
statuses. They are not ML attack probabilities, and legitimate requests may
match. The monitor does not block requests or automatically connect to a website.
HTTP access logs do not supply the NSL-KDD classifier's 41 connection features.

## Data Handling

| Input | Limits and checks |
|---|---|
| Connection CSV | UTF-8, 2 MiB maximum, 1-500 rows, exactly 41 predictors |
| Access log | UTF-8, 2 MiB maximum, up to 5,000 nonblank lines |
| Numeric predictors | Finite values, validated indicators/rates and count ceiling of 1e12 |
| Log dates | Supported years 1970-2100; invalid records are counted and excluded |

Missing or invalid connection values are rejected rather than silently imputed.
Archives, URL fetching, host file-path selection, model uploads and packet capture
are not available. Exported CSV cells are protected against formula-prefix
interpretation by spreadsheet applications.

Uploaded content and derived results remain in the visitor's session and are
not written to shared server files or global data caches. Public model resources
are immutable after loading; predictions and explanations use a resource lock
and bounded workers. Clear session data removes app-private session values and
resets upload widgets. This is not a guarantee of forensic erasure from the
browser or hosting provider. Sensitive logs require appropriate authorization
and redaction before upload.

## Local Installation

From a source checkout, in an activated Python 3.12 environment:

```bash
python -m pip install -r app/requirements.txt
python -m streamlit run app/modern_app.py
```

The included reference bundle supplies models, examples and evidence; startup
does not train, download datasets or regenerate notebooks. The supported
source setup is shown above. The [local package](local-package.md) provides the
same reference runtime through the `network-intrusion-monitor` command. The
earlier package and its `intrusion-monitor` command remain available separately.

LightGBM requires OpenMP. Linux dependencies are listed in
[packages.txt](../packages.txt); other platforms are covered by the
[official installation guide](https://lightgbm.readthedocs.io/en/stable/Installation-Guide.html).
The included Codespaces configuration uses Python 3.12, installs these runtime
dependencies and forwards port 8501. Codespaces is a development environment,
not the public hosting service.

## Release Assets

`dashboard_assets/reference_v1/` is the bundle directory name, not the app's
edition number. It contains the v3-selected pipelines, demonstration inputs,
training SHAP background, evidence, importance tables and a display subsample of
the validation curve. Demonstrations use the first ten available test records
per category and are not an accuracy sample.

Models use lossless xz compression. The loader checks required files, checksums,
Python major/minor and recorded package versions before using trusted
repository-owned model bytes. Pickle/joblib loading can execute code; checksums
verify identity but do not establish trust in an arbitrary model producer.
Public inputs never enter a model-deserialization path.

For maintainers reproducing a bundle from a trusted completed study:

```bash
python -B scripts/export_dashboard_bundle.py --trust-local-models
```

This is a release-build operation, not an installation step. Existing output
destinations are refused. Source studies and deployment bundles are separate
artifacts with recorded provenance.

## Deployment

The existing Streamlit deployment configuration is:

| Setting | Value |
|---|---|
| Repository | `gokul-debugger/network-intrusion-detection-system` |
| Hosting ref | `feature/modern-upgrade` |
| Entrypoint | `app/modern_app.py` |
| Python | 3.12 |
| Python dependencies | `app/requirements.txt` |
| Linux dependencies | Root `packages.txt` |

The stable source lives on `main`; the hosting ref controls the existing app's
deployed checkout independently. Both editions' coordinates are documented in
[the edition guide](dashboard_editions.md#deployment-configuration).
No application secrets are required. Root Streamlit configuration enables
XSRF/CORS protections, bounds uploads, disables usage telemetry and suppresses
detailed public exception displays. These controls are not production security
certification or a measured availability/load guarantee.

## Attribution

NSL-KDD: [University of New Brunswick dataset description](https://www.unb.ca/cic/datasets/nsl.html).
M. Tavallaee, E. Bagheri, W. Lu and A. A. Ghorbani, *A detailed analysis of the
KDD CUP 99 data set*, IEEE CISDA 2009,
[DOI: 10.1109/CISDA.2009.5356528](https://doi.org/10.1109/CISDA.2009.5356528).
Examples, explanation backgrounds and models derive from that benchmark.
The repository's MIT software licence does not relicense source datasets.
