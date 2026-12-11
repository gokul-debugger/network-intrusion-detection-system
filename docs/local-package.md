# Local Dashboard Package

The local package exposes `network-intrusion-monitor` and
`python -m network_intrusion_monitor` as local dashboard launchers. Its import
namespace is `network_intrusion_monitor`; the distribution name is
`network-intrusion-monitor`.
Python 3.12 and the reference runtime's exact package
versions are required. This package is separate from the existing hosted apps;
building or installing it does not update a deployment or train a model.

## Build

Use an isolated build environment and a destination outside the source checkout:

```bash
python -m pip install -r requirements-packaging.txt
python -m build --outdir /path/to/new-package-output
python -m twine check /path/to/new-package-output/*
```

The package version is an alpha pre-release, `0.1.0a2`. A local build does
not reserve the distribution name or publish it to PyPI.

The Hatch build hook verifies the existing reference bundle's checksums and
requires dependency pins to match `app/requirements.txt`. It maps an explicit
allowlist of unchanged app sources and assets into private wheel resources,
rather than maintaining a second manually edited implementation. The sdist
contains the same allowlisted source inputs so its wheel can be rebuilt without
the original checkout or downloaded datasets.

## Install and Launch

In a separate activated Python 3.12 environment, from outside the checkout:

```bash
python -m pip install /path/to/new-package-output/network_intrusion_monitor-0.1.0a2-py3-none-any.whl
network-intrusion-monitor --version
network-intrusion-monitor --check
network-intrusion-monitor --port 8520
```

| Option | Behavior |
|---|---|
| `--version` | Print the package version without loading models |
| `--check` | Verify packaged file checksums and installed dependency versions, then exit |
| `--port PORT` | Select a local port between 1 and 65535; default 8501 |
| `--headless` | Start without automatically opening a browser |
| `--help` | Show the launcher options |

The resource check does not deserialize models or prove that a platform has
all required native libraries. LightGBM requires OpenMP; see the
[official platform guide](https://lightgbm.readthedocs.io/en/stable/Installation-Guide.html).
An occupied port is reported rather than stopping another application.

## Runtime Boundaries

The child server binds only to `127.0.0.1`. It runs in a temporary directory with
the bundled theme and configuration. CLI options retain XSRF/CORS protections,
the 2 MiB upload limit, redacted public errors and disabled telemetry. Inherited
Python import-path and Streamlit environment overrides are removed. The launcher
does not modify the caller's working directory or write into installed assets.
Process termination is forwarded and the temporary working directory is removed
on normal shutdown or a handled interrupt.

The wheel contains the current NSL-KDD app, its existing models and small demo/
background tables, benchmark evidence, configuration and attribution notice.
It excludes full datasets, notebooks, original v1 assets, CIC sources/models,
saved experiment directories, credentials and local progress files. It does not
provide a training command or an untrusted model-upload interface.

The internal `src` compatibility modules exist only beneath the private app
resource tree. They are added to the dashboard child process's import path, not
installed as a top-level public package. Some modules retain research helper
definitions needed by the original app's imports; installation and startup do
not execute those functions.

## Earlier Package Compatibility

`intrusion-monitor-workbench==0.1.0a1` remains on PyPI with its original
`intrusion-monitor` command and `intrusion_monitor_workbench` namespace. It is
not removed, redirected or automatically upgraded by installing the new name.
The new distribution does not install the old command or namespace, allowing
both releases to coexist without shared package-owned files.

To use the new name in an activated Python 3.12 environment:

```bash
python -m pip install network-intrusion-monitor==0.1.0a2
network-intrusion-monitor --check
network-intrusion-monitor
```

Both packages contain the same reference model and app resources. The package
rename does not alter the existing hosted apps, datasets or benchmark results.

## Validation

Package acceptance checks include a wheel/sdist metadata check, rebuilding the
wheel from the sdist, clean-environment dependency installation, CLI diagnostics,
same-input prediction comparison, all four app workspaces, SHAP reconstruction,
corruption handling, port conflicts and child-process cleanup. Model-fitting
guards accompany app checks. Original source, model, notebook and result hashes
are checked independently of build outputs.

The installed-app check's `--check-legacy` option additionally verifies both
module launchers and rejects overlapping installed files when the original
package is present. CI checks the new package independently before installing
the earlier package and repeating the dashboard checks with both installed.

Published versions are listed on
[PyPI](https://pypi.org/project/network-intrusion-monitor/). Source builds and
local wheel installation remain available independently of a hosted website.
The release workflow builds and tests distributions before Trusted Publishing;
release tags must match the installed package version.
