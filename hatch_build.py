"""Include both local interfaces as private resources, never a global src API."""

import hashlib
import json
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
import tomllib

from hatchling.builders.hooks.plugin.interface import BuildHookInterface
from packaging.requirements import Requirement


RUNTIME_FILES = (
    "app/modern_app.py",
    "app/pages/connections.py", "app/pages/evidence.py",
    "app/pages/explanations.py", "app/pages/traffic.py",
    "src/__init__.py", "src/config.py", "src/dashboard_bundle.py",
    "src/dashboard_inputs.py", "src/dashboard_ui.py", "src/web_traffic.py",
    "src/explainability.py", "src/evaluation_v2.py", ".streamlit/config.toml",
)
UI_FILES = (
    "ui_preview/__init__.py", "ui_preview/server.py",
    "ui_preview/static/index.html", "ui_preview/static/styles.css",
    "ui_preview/static/app.js", "ui_preview/static/vendor/lucide.min.js",
    "ui_preview/static/vendor/LICENSE", "ui_preview/static/vendor/README.md",
)
BUNDLE = "dashboard_assets/reference_v1"
BUNDLE_FILES = frozenset({
    "binary.joblib", "multiclass.joblib", "examples.csv", "background.csv",
    "test_metrics.json", "selection.json", "data_audit.json", "threshold_curve.csv",
    "binary_global_importance.csv", "multiclass_global_importance.csv",
})


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def resource_files(root):
    manifest = json.loads((root / BUNDLE / "manifest.json").read_text())
    if manifest.get("dataset") != "NSL-KDD reference" or set(manifest["files_sha256"]) != BUNDLE_FILES:
        raise ValueError("The package requires the explicit NSL-KDD reference bundle")
    names = [*RUNTIME_FILES, *UI_FILES, f"{BUNDLE}/manifest.json", *(f"{BUNDLE}/{name}" for name in sorted(BUNDLE_FILES))]
    result = {}
    for name in names:
        relative = PurePosixPath(name)
        path = root.joinpath(*relative.parts)
        if (relative.is_absolute() or ".." in relative.parts or not path.is_file()
                or path.is_symlink() or not path.resolve().is_relative_to(root.resolve())):
            raise ValueError(f"Missing or unsafe package resource: {name}")
        result[name] = path
    for name, expected in manifest["files_sha256"].items():
        if digest(result[f"{BUNDLE}/{name}"]) != expected:
            raise ValueError(f"Reference bundle checksum mismatch: {name}")
    return result


class CustomBuildHook(BuildHookInterface):
    def initialize(self, version, build_data):
        root = Path(self.root)
        sources = resource_files(root)
        project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
        declared = {str(Requirement(value)) for value in project["dependencies"]}
        deployed = {str(Requirement(line)) for filename in ("app/requirements.txt", "requirements-ui.txt")
                    for line in (root / filename).read_text().splitlines() if line.strip()}
        if declared != deployed:
            raise ValueError("Package dependency pins must match the tested dashboard runtime")
        packages = {}
        for value in declared:
            requirement = Requirement(value)
            specs = list(requirement.specifier)
            if len(specs) != 1 or specs[0].operator != "==" or requirement.marker or requirement.extras:
                raise ValueError("The frozen dashboard requires exact runtime dependency pins")
            packages[requirement.name] = specs[0].version
        included = build_data.setdefault("force_include", {})
        if self.target_name == "sdist":
            included.update({str(path): name for name, path in sources.items()})
            return
        if self.target_name != "wheel":
            raise ValueError("Only wheel and sdist builds are supported")
        included.update({str(path): f"network_intrusion_monitor/_app/{name}" for name, path in sources.items()})
        self._temporary = TemporaryDirectory(prefix="intrusion-monitor-build-")
        path = Path(self._temporary.name) / "runtime-manifest.json"
        path.write_text(json.dumps({
            "schema_version": 2, "dataset": "NSL-KDD reference", "python": "3.12",
            "runtime_packages": dict(sorted(packages.items())),
            "files_sha256": {name: digest(source) for name, source in sorted(sources.items())},
        }, indent=2) + "\n")
        included[str(path)] = "network_intrusion_monitor/runtime-manifest.json"

    def finalize(self, version, build_data, artifact_path):
        temporary = getattr(self, "_temporary", None)
        if temporary is not None:
            temporary.cleanup()
