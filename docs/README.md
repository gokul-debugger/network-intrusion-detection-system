# Documentation

Network Intrusion Monitor provides an interactive NSL-KDD application and separate,
reproducible intrusion-detection studies. This guide distinguishes application
features, archived benchmark evidence and research reproduction.

## Application

| Guide | Contents |
|---|---|
| [Application guide](dashboard.md) | Connection inputs, explanations, evidence views, log analysis, privacy, local setup and deployment |
| [Local package](local-package.md) | Wheel installation, launcher options, runtime boundaries and release checks |
| [Edition comparison](dashboard_editions.md) | Current v2 and original v1 capabilities, same-input comparison and historical screenshots |
| [Explanation methods](explainability.md) | SHAP background, output scales, feature grouping and trust boundaries |
| [Explanation verification](explainability_check.md) | Recorded numerical checks and exported figures |

## Research

| Guide | Contents |
|---|---|
| [Research setup](research.md) | Dataset locations, notebook sequence, historical results and evaluation entrypoints |
| [NSL-KDD evaluation v2](evaluation_v2.md) | Training-data group-aware model selection and retrospective test reporting |
| [NSL-KDD evaluation v3](evaluation_v3.md) | LightGBM candidates, validation-selected thresholds and harder-subset checks |
| [Recorded NSL-KDD benchmark](evaluation_v3_smoke_study.md) | Model choices, metrics, overlap findings and reproduction identities |
| [Corrected CIC-IDS2017 baseline](cicids2017_baseline.md) | Temporal study, row/group metrics, family failures and interpretation |
| [CIC preparation](cicids2017_protocol.md) | Source identity, label policy, exclusions, grouping and partition rules |
| [CIC binary runner](cicids2017_binary.md) | Required inputs, verification-first execution, candidate roster and artifacts |
| [CIC aggregate evidence](cicids2017_baseline.json) | Archived metrics, runtime versions, source hashes and distribution scope |
| [CIC dataset identity](cicids2017_release.json) | Pinned source bytes, attribution and distribution status |

## Development

- [Contributing and tests](../CONTRIBUTING.md)
- [Product roadmap](upgrade_roadmap.md)
- [Software licence](../LICENSE)

**Version labels:** app v1/v2 identify interfaces and model bundles; evaluation
v2/v3 identify NSL-KDD protocols. The CIC baseline has its own study identifier
and is not a deployed prediction mode. Its scores and NSL-KDD scores describe
different datasets and cannot establish a controlled model ranking.
