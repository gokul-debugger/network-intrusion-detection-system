# Network Intrusion Monitor

Case study and project notes: [debuggerpaco.pages.dev/network-intrusion-detection-system](https://debuggerpaco.pages.dev/network-intrusion-detection-system/)

A network-traffic analysis dashboard for explainable connection scoring,
web-access-log inspection and reproducible intrusion-detection evaluation.
Explore model decisions, inspect their evidence and see where detection fails.

<p>
  <a href="https://network-intrusion-monitor.streamlit.app/"><img src="https://img.shields.io/badge/Open_App-Intrusion_Detector_v2-167D8D?style=for-the-badge&logo=streamlit&logoColor=white" alt="Open the Intrusion Detector v2 dashboard"></a>
  <a href="docs/README.md"><img src="https://img.shields.io/badge/Read-Documentation-2457A7?style=for-the-badge&logo=readthedocs&logoColor=white" alt="Read the documentation"></a>
  <a href="#run-locally"><img src="https://img.shields.io/badge/Run-Locally-455A64?style=for-the-badge&logo=python&logoColor=white" alt="Install and run the dashboard locally"></a>
  <a href="https://pypi.org/project/network-intrusion-monitor/"><img src="https://img.shields.io/badge/PyPI-network--intrusion--monitor-3775A9?style=for-the-badge&logo=pypi&logoColor=white" alt="Install Network Intrusion Monitor from PyPI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code_License-MIT-8B6508?style=for-the-badge" alt="Read the MIT software license"></a>
  <a href="https://doi.org/10.5281/zenodo.25119949"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25119949-1682D4?style=for-the-badge&logo=zenodo&logoColor=white" alt="Cite the Network Intrusion Monitor software archive"></a>
</p>

**The interactive app uses NSL-KDD.** The corrected CIC-IDS2017 study is a
separate offline research workflow. Neither is a production security appliance.

## Capabilities

| Workspace | What you can do |
|---|---|
| Connections | Score reference examples, enter all 41 connection features, or upload a bounded CSV batch. Inspect binary and attack-category predictions separately. |
| Explanations | Explore global SHAP importance and local feature contributions, with the explained model output and units identified. |
| Model evidence | Inspect class support, confusion matrices, validation threshold tradeoffs and the dependent KDDTest-21 benchmark. |
| Traffic logs | Inspect synthetic traffic or uploaded Apache/Nginx-style logs, filter requests and compare transparent rule scores. |

Binary decisions support a session-only threshold override. Published benchmark
metrics always use the recorded decision policy. Log rules are independent of
the connection classifiers; they neither infer missing network measurements nor
block traffic.

## Run Locally

Use Python 3.12. The dashboard includes its reference model bundle, so startup
does not require training, notebooks or a traffic simulator.

```bash
git clone https://github.com/gokul-debugger/network-intrusion-detection-system.git
cd network-intrusion-detection-system
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r app/requirements.txt
python -m streamlit run app/modern_app.py
```

On Windows, create the environment with `py -3.12 -m venv .venv`, then activate
it with `.venv\Scripts\Activate.ps1` in PowerShell. LightGBM requires an OpenMP
runtime; Linux system dependencies are
listed in [packages.txt](packages.txt). See the
[LightGBM installation guide](https://lightgbm.readthedocs.io/en/stable/Installation-Guide.html)
for platform-specific setup.

Alternatively, install the packaged dashboard in an isolated Python 3.12 environment:

```bash
python -m pip install network-intrusion-monitor==0.1.0a3
network-intrusion-monitor
```

The package opens the dedicated local browser UI. Use
`network-intrusion-monitor --ui streamlit` for the earlier Streamlit interface.

The [package guide](docs/local-package.md) covers runtime requirements, launch
options and compatibility with the earlier `intrusion-monitor-workbench` package.
[Application setup, input formats and deployment](docs/dashboard.md).

## Benchmark Evidence

### NSL-KDD App Models

The current app uses LightGBM pipelines selected by training-data validation.
Evaluation protocol v3 selected the binary cutoff before scoring either test
benchmark.

| Benchmark | Attack precision | Attack recall | Attack F1 | Category macro-F1 |
|---|---:|---:|---:|---:|
| KDDTest+ | 96.87% | 68.68% | 80.38% | 57.47% |
| KDDTest-21 | 95.30% | 58.57% | 72.55% | 48.18% |

KDDTest-21 is a harder subset of KDDTest+, not an independent dataset. Historical
test inspection, train/test feature overlaps and weak minority-category
performance limit interpretation. These figures do not estimate detection on
today's network traffic. [Full protocol and results](docs/evaluation_v3_smoke_study.md).

### Corrected CIC-IDS2017 Study

The separate CNS2022-corrected study evaluates binary detection across capture
days using 80 predictors, dependency-group overlap purging and validation-only
model/cutoff selection. Logistic Regression won the fixed candidate comparison.

| Friday test measure | Row-based | Dependency-group-balanced |
|---|---:|---:|
| F1 | 94.70% | 93.43% |
| False-positive rate | 4.40% | 2.69% |
| Botnet detection recall | 0.00% | 0.00% |
| Portscan detection recall | 91.63% | 20.49% |

All **736 Botnet records were missed**. Repeated scans and a DDoS-heavy attack
mixture make aggregate scores insufficient evidence of broad attack coverage.
These are retrospective research results, not a CIC prediction mode in the app,
and they cannot be ranked against NSL-KDD as a controlled comparison.
[Study and limitations](docs/cicids2017_baseline.md) |
[Machine-readable aggregates](docs/cicids2017_baseline.json).

## Inside an Explanation

![Grouped global SHAP contributions to the binary LightGBM attack log-odds on 32 sampled NSL-KDD test connections](docs/assets/shap_binary_global.png)

This figure describes one recorded model, sample and training background. SHAP
contributions explain model outputs, not causal relationships or proof of an
attack. The app also provides local waterfall explanations.
[Output scales, examples and verification](docs/explainability_check.md).

## Editions and Research Workflows

| Component | Purpose | Access |
|---|---|---|
| Intrusion Detector v2 | Current interactive NSL-KDD app: LightGBM, SHAP, manual/CSV inputs and evidence views | [Open app](https://network-intrusion-monitor.streamlit.app/) |
| Intrusion Detector v1 | Original HistGradientBoosting model demonstration | [Open original demo](https://network-intrusion-original.streamlit.app/) |
| CIC-IDS2017 baseline | Separate offline binary evaluation with temporal and dependency-group controls | [Research documentation](docs/cicids2017_baseline.md) |

App editions **v1/v2** and evaluation protocols **v2/v3** are separate version
labels. The original source is available on
[`legacy/nsl-kdd`](https://github.com/gokul-debugger/network-intrusion-detection-system/tree/legacy/nsl-kdd).
[Edition differences and same-input comparison](docs/dashboard_editions.md).

## Data Handling and Limits

- Connection uploads require exactly the 41 NSL-KDD predictors, up to 500 rows
  and 2 MiB. Logs accept up to 5,000 nonblank lines within the same byte limit.
- User uploads and results are session-scoped, not saved as shared server files.
  IP display masking is enabled by default for logs; input data are still processed
  in memory by the hosting provider.
- Model scores are not calibrated real-world risk estimates. An unflagged record
  is not a guarantee of safety, and a rule match is not proof of an intrusion.
- The app does not capture packets, connect automatically to a website, provide
  continuous sensor ingestion or enforce network blocking.
- The benchmarks are historical laboratory datasets. Independent contemporary
  traffic validation and operational monitoring are outside the current evidence.

[Input validation and privacy details](docs/dashboard.md#data-handling) |
[Research limitations](docs/research.md#interpreting-results).

## Documentation

- [App guide and deployment](docs/dashboard.md)
- [Original edition and comparison](docs/dashboard_editions.md)
- [Dataset setup, notebooks and evaluation workflows](docs/research.md)
- [CIC-IDS2017 methods and evidence](docs/cicids2017_baseline.md)
- [Development and tests](CONTRIBUTING.md)
- [Roadmap](docs/upgrade_roadmap.md)

## Citation

If you use Network Intrusion Monitor in research or a published workflow, cite
the software version used. The archived source snapshot
[0.1.0a3+git.7351e32](https://doi.org/10.5281/zenodo.25119949) is available on
Zenodo, with citation metadata in [CITATION.cff](CITATION.cff).
Dataset and original-method citations remain separate from the software citation;
retain the NSL-KDD and corrected CIC-IDS2017 attributions for the workflows used.

## License and Attribution

The software is [MIT licensed](LICENSE). Dataset terms are separate from the
software licence. NSL-KDD attribution is in the
[app documentation](docs/dashboard.md#attribution); corrected CIC-IDS2017 source
identities, citations and distribution status are in its
[dataset metadata](docs/cicids2017_release.json).

Maintained by [Gokul Krishna](https://github.com/gokul-debugger).
