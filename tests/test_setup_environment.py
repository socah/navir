import subprocess
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SETUP_SCRIPT = ROOT / "scripts" / "setup" / "setup_venv.sh"


class SetupEnvironmentTests(unittest.TestCase):
    def run_setup(self, *arguments, check=True):
        return subprocess.run(
            [str(SETUP_SCRIPT), *arguments],
            cwd=ROOT,
            check=check,
            capture_output=True,
            text=True,
        )

    def test_help_documents_all_profiles(self):
        output = self.run_setup("--help").stdout
        for profile in ("full", "minimal", "edge"):
            self.assertIn(profile, output)

    def test_profile_is_required(self):
        result = self.run_setup("--dry-run", check=False)
        self.assertEqual(result.returncode, 2)
        self.assertIn("--profile must be one of", result.stderr)

    def test_each_profile_selects_expected_requirements(self):
        requirements = {
            "full": ("requirements.lock", "requirements-gpu.txt"),
            "minimal": ("requirements-minimal.txt",),
            "edge": ("requirements-edge.txt",),
        }
        for profile, expected_files in requirements.items():
            with self.subTest(profile=profile):
                result = self.run_setup(
                    "--profile",
                    profile,
                    "--skip-system-packages",
                    "--dry-run",
                )
                for expected_file in expected_files:
                    self.assertIn(str(ROOT / expected_file), result.stdout)
                self.assertIn(f"Installed profile: {profile}", result.stdout)


if __name__ == "__main__":
    unittest.main()
