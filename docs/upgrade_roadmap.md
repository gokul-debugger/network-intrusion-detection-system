# Product Roadmap

Network Intrusion Monitor combines an interactive benchmark application with separately
versioned intrusion-detection research. A new experiment is not automatically
a new app release or a more effective detector.

## Available Today

| Component | Status | Documentation |
|---|---|---|
| NSL-KDD connection analysis | Current v2 app: examples, manual/CSV input, binary and category predictions | [Application guide](dashboard.md) |
| Model explanations | Global SHAP importance and bounded local explanations | [Explanation methods](explainability.md) |
| Benchmark evidence | Validation-selected models/cutoff, class reports and dependent KDDTest-21 comparison | [NSL-KDD results](evaluation_v3_smoke_study.md) |
| Web-log inspection | Synthetic or uploaded logs, transparent rules and IP display masking | [Traffic workspace](dashboard.md#traffic-logs) |
| Original model demo | Separately accessible v1 application and original source branch | [Edition guide](dashboard_editions.md) |
| Local dashboard package | Installable v2 reference runtime and loopback-only launcher | [Package guide](local-package.md) |
| Corrected CIC-IDS2017 baseline | Completed offline binary study with temporal/group-aware evaluation | [Research evidence](cicids2017_baseline.md) |

## Next Product Milestones

| Milestone | Acceptance criteria |
|---|---|
| Unified research workspace | Interactive family-support, row/group metric and failure-case views; archived evidence clearly separated from live predictions |
| Release performance profile | Measured startup, memory, batch prediction and explanation costs on declared hardware; bounded public inputs |
| Deployment verification | Tested preview, correct model/schema labels, privacy checks and a verified URL before release promotion |

The local package runs the reference dashboard on the user's machine. Its
wheel contains the existing NSL-KDD runtime and release assets, with fixed
dependency versions; public hosting remains a separate service. Package releases
use a gated build, clean-install check and Trusted Publishing workflow.

## Research Priorities

The CIC baseline exposes zero Botnet recall, weak group-balanced Portscan recall
and limited web-attack coverage. Detection improvements will be evaluated by
family coverage and false-alert tradeoffs, not aggregate scores alone.

- Representative Botnet and scan development data with compatible feature
  definitions and independently separated evaluation sources.
- Family-coverage and false-alert reporting alongside aggregate metrics.
- Calibration, threshold transfer and uncertainty analysis with adequate
  independent support.
- Explicit sensor/export timing and dependence checks before continuous-flow
  monitoring claims.

Additional datasets and context features are not part of the current release.
Historical test results remain retrospective; later choices informed by them
need untouched evaluation data for new generalisation claims.

## Release Structure

| Reference | Responsibility |
|---|---|
| `main` | Stable application and supported research source |
| `legacy/nsl-kdd` | Original NSL-KDD source edition |
| `feature/modern-upgrade` | Existing hosting ref for the two public apps |
| Task branches | Reviewed implementation changes before integration |

Models, schemas and dataset labels are explicit release contracts. NSL-KDD's
41 predictors cannot be replaced by CIC columns without a separate adapter and
model release. Historical studies retain their source snapshots, input hashes,
decision policies and result identities.

Tested task changes can be integrated into `main` without advancing a hosting
ref. Deployment updates are verified separately against the intended entrypoint,
dependency set and bundle. Release tags identify stable snapshots; experimental
output directories are write-once and not deployment defaults.

Development checks and artifact-handling guidance are in
[CONTRIBUTING.md](../CONTRIBUTING.md). Dataset licences and permitted asset
distribution are reviewed independently of the software's MIT licence.
