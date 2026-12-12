# Network Intrusion Monitor

A local browser dashboard for explainable NSL-KDD connection scoring,
benchmark evidence and bounded Apache/Nginx log inspection.

The package includes the existing Intrusion Detector v2 reference runtime,
checksum-verified NSL-KDD model bundle, demonstration inputs and explanation
background. Startup does not download a dataset, fit a model or run notebooks.
The app is a benchmark analysis tool, not a production IDS or automatic network
blocking service.

## Installation

This is an early pre-release. Python **3.12** is required because the
frozen model bundle uses that runtime and exact recorded numerical dependencies.
In an activated, isolated environment:

```bash
python -m pip install network-intrusion-monitor==0.1.0a3
network-intrusion-monitor --check
network-intrusion-monitor
```

The launcher binds to `127.0.0.1`, opens the local dashboard and stops with
Ctrl+C. Choose `--port 8520` if the default port 8501 is occupied, or use
`--headless` to open the displayed URL manually. `python -m network_intrusion_monitor`
provides the same interface.

The default interface provides a dedicated connections table, model-evidence
workspace, SHAP charts and traffic-log analysis. The earlier Streamlit interface
remains available with `network-intrusion-monitor --ui streamlit`. Both interfaces
use the same frozen models and feature validation; switching interfaces does not
change the trained model, stored threshold or benchmark evidence.

LightGBM needs an OpenMP runtime. See its
[installation guide](https://lightgbm.readthedocs.io/en/stable/Installation-Guide.html)
for platform requirements. The package deliberately pins the versions used by
the reference models; it is not compatible with arbitrary dependency upgrades.

## Workspaces

- Connection scoring from reference examples, full manual input or bounded CSVs.
- Independent binary and attack-category predictions with a session-only cutoff
  override; published benchmark metrics retain their recorded policy.
- Global and local SHAP explanations with explicit output scales.
- Class support, confusion matrices, validation tradeoffs and the dependent
  KDDTest-21 comparison.
- Synthetic or uploaded access logs with transparent rule scores and IP display
  masking. Rules are separate from the connection classifiers.

Connection uploads require exactly the 41 NSL-KDD predictors and allow up to
500 rows / 2 MiB. Log uploads allow up to 5,000 nonblank lines / 2 MiB.
The browser interface keeps inputs in the current tab and processes requests in
memory; reloading clears the tab's state. The Streamlit interface retains its
session-only inputs. Neither saves uploads as shared server files. The
launcher uses a temporary working directory and bundled configuration rather
than reading configuration from the directory where the command was invoked.

The package does not include full research data, the original v1 bundle,
CIC-IDS2017 models or training entrypoints. Internal compatibility code is a
private app resource, not an installed public `src` API. Scores are not calibrated
real-world risk estimates, and historical benchmark results do not establish
prospective detection effectiveness.

## Project and Attribution

[Source and full documentation](https://github.com/gokul-debugger/network-intrusion-detection-system)
| [Report an issue](https://github.com/gokul-debugger/network-intrusion-detection-system/issues)

Software: MIT. Dataset rights are separate. The bundled reference assets derive
from [NSL-KDD](https://www.unb.ca/cic/datasets/nsl.html), described by Tavallaee,
Bagheri, Lu and Ghorbani, *A detailed analysis of the KDD CUP 99 data set*, IEEE
CISDA 2009, DOI: [10.1109/CISDA.2009.5356528](https://doi.org/10.1109/CISDA.2009.5356528).
The installed package includes a data/model attribution notice.
Lucide icons are bundled with their upstream licence, and chart scripts come
from the installed Plotly runtime. The browser UI does not require a CDN.

## Earlier Package Compatibility

The earlier [`intrusion-monitor-workbench` package](https://pypi.org/project/intrusion-monitor-workbench/)
remains available at version `0.1.0a1` and retains its `intrusion-monitor` command.
The new distribution uses a separate `network_intrusion_monitor` namespace and
`network-intrusion-monitor` command, so both can be installed together without
overwriting each other's files. Installing the new name does not automatically
upgrade or remove the earlier package. Both use the same frozen reference models;
the browser UI does not change predictions or the hosted dashboards.
