"""Build-input safety checks; executable with unittest in the build environment."""

import importlib.util
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]
HAS_HATCH = importlib.util.find_spec("hatchling") is not None


@unittest.skipUnless(HAS_HATCH, "Install requirements-packaging.txt for build-hook checks")
class BuildInputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("package_build_hook", ROOT / "hatch_build.py")
        cls.hook = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.hook)

    def test_allowlist_contains_only_current_app_and_frozen_reference_bundle(self):
        files = self.hook.resource_files(ROOT)
        self.assertEqual(len(files), 33)
        self.assertTrue(all(not any(word in name for word in ("legacy", "cicids", "notebooks", "Dataset/", "runs/")) for name in files))
        self.assertNotIn("src/intrusion_monitor_workbench/cli.py", files)
        self.assertNotIn("src/network_intrusion_monitor/cli.py", files)
        for name in self.hook.UI_FILES:
            self.assertIn(name, files)
        self.assertNotIn("ui_preview/tests/test_api.py", files)

    def test_missing_browser_script_prevents_build(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            self.copy_inputs(root)
            (root / "ui_preview/static/app.js").unlink()
            with self.assertRaisesRegex(ValueError, "Missing"):
                self.hook.resource_files(root)

    def copy_inputs(self, target):
        for name, source in self.hook.resource_files(ROOT).items():
            path = target / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, path)

    def test_corrupt_model_prevents_build_without_deserializing_it(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            self.copy_inputs(root)
            (root / "dashboard_assets/reference_v1/binary.joblib").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "checksum"):
                self.hook.resource_files(root)

    def test_missing_runtime_file_prevents_build(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            self.copy_inputs(root)
            (root / "app/pages/traffic.py").unlink()
            with self.assertRaisesRegex(ValueError, "Missing"):
                self.hook.resource_files(root)

    def test_symbolic_link_resource_prevents_build(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            self.copy_inputs(root)
            target = root / "src/config.py"
            target.unlink()
            target.symlink_to(ROOT / "src/config.py")
            with self.assertRaisesRegex(ValueError, "unsafe"):
                self.hook.resource_files(root)


if __name__ == "__main__":
    unittest.main()
