# Contributing

Contributions can improve application usability, input validation, reproducible
evaluation, documentation or test coverage. Dataset and model changes require
explicit evidence about schema, provenance and evaluation rather than an assumed
performance improvement.

## Development Setup

Use a source checkout and an isolated Python 3.12 environment. Install the
application and research-test dependencies from the project root:

```bash
python -m pip install -r app/requirements.txt -r requirements-cicids2017.txt
```

LightGBM requires OpenMP; the application guide documents
[platform setup](docs/dashboard.md#local-installation). Original-edition
compatibility checks use a separate environment with
`app/legacy/requirements.txt` and pytest, as recorded in the CI workflow.

## Tests

```bash
MPLBACKEND=Agg python -B -m pytest tests -p no:cacheprovider -W error::FutureWarning
```

The suite uses synthetic inputs, including tiny model fits in some evaluation
tests. It does not download a research dataset or execute a full-data experiment.
Focused checks can select individual modules, for example:

```bash
python -B -m pytest tests/test_dashboard_deployment.py tests/test_cicids2017_release.py -p no:cacheprovider
```

Passing tests establishes software checks, not scientific novelty, independent
validation or a production security guarantee. Training commands and their data
requirements are documented separately in the [research guide](docs/research.md).

## Package Checks

The wheel and source distribution use an explicit application/resource allowlist.
Build tools are separate from runtime dependencies:

```bash
python -m pip install -r requirements-packaging.txt
python -B tests/test_package_build.py
```

The [package guide](docs/local-package.md) documents building into a new external
directory and testing an installed wheel outside the checkout. The installed-app
check is `scripts/check_installed_package.py`; it blocks model fitting and verifies
predictions, app workspaces, explanations, input handling and session isolation.
The package workflow runs these checks before a release can reach PyPI.

## Change Boundaries

- Keep application behavior, research protocol changes and dataset adapters
  reviewable as distinct concerns. A documentation change should not modify a
  model, notebook output or deployed bundle.
- Preserve recorded study identities and results. New experiments use new output
  directories and manifests rather than overwriting earlier evidence.
- Changes to input features, label policies, preprocessing, threshold selection
  or grouping require a declared protocol and appropriate regression coverage.
- Raw captures, visitor uploads, credentials and personal progress notes are not
  contribution artifacts. Dataset-derived assets require permission and attribution
  independently of the code licence.
- Model-loading paths accept trusted release artifacts, not arbitrary public
  pickle/joblib uploads. Input bounds and session isolation are part of the app's
  supported behavior.

## Documentation

Public documentation describes available behavior and reproducible methods.
Installation commands must exist and match the source; future capabilities
belong in the [roadmap](docs/upgrade_roadmap.md), labelled as planned.
Metrics identify their dataset, partition, class support and decision policy.
Results from different datasets are not a controlled model comparison.

The README introduces the application; the [documentation index](docs/README.md)
links to detailed guides. Historical model tables and reproduction commands live
in the research documentation, not in application startup instructions. Example
screenshots identify the edition shown. Changes to links, heading anchors and
commands should be checked alongside prose.

## Pull Requests

Describe the behavior changed, the reason for the change, checks actually run
and any untested paths. Keep unrelated artifacts out of the diff. Existing
original-edition source, model bundles and saved research evidence remain stable
unless they are the explicit subject of a separately reviewed change.

Application deployment is a separate release action: the current hosting ref
can differ from the stable source branch. [Deployment coordinates](docs/dashboard_editions.md#deployment-configuration)
identify the entrypoints and bundles for each app.
