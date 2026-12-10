import unittest

from utils.run_naming import resumed_friendly_name


class RunNamingTests(unittest.TestCase):
    def checkpoint(self, run):
        return f"/runs/experiment/{run}/checkpoints/last_epoch_53_score_5.49"

    def test_preserves_full_friendly_name_without_duplicating_seed(self):
        path = self.checkpoint("2026-10-27_11-59-05_triumphant_takahe_seed42")
        self.assertEqual(resumed_friendly_name(path), "triumphant_takahe")
        child = self.checkpoint("2026-10-27_15-24-29_triumphant_takahe_seed42")
        self.assertEqual(resumed_friendly_name(child), "triumphant_takahe")

    def test_legacy_run_names_remain_supported(self):
        cases = {
            "2026-10-27_11-59-05_triumphant_takahe": "triumphant_takahe",
            "2026-10-27_15-24-29_takahe_seed42_seed42": "takahe",
            "2026-10-27_15-24-29_triumphant_takahe_seed42_seed42": "triumphant_takahe",
            "2026-10-27_15-24-29_triumphant_takahe_seed43_quant_seed43_quant": "triumphant_takahe",
            "2026-10-27_15-24-29_triumphant_takahe_quant": "triumphant_takahe",
            "2026-10-27_15-24-29_a_longer_friendly_name_seed42": "a_longer_friendly_name",
            "legacy_custom_name_seed42": "legacy_custom_name",
        }
        for run, expected in cases.items():
            with self.subTest(run=run):
                self.assertEqual(resumed_friendly_name(self.checkpoint(run)), expected)

    def test_checkpoint_directories_files_and_trailing_slashes(self):
        path = self.checkpoint("2026-10-27_11-59-05_triumphant_takahe_seed42")
        for candidate in (path, path + "/", path + "/model.keras", path + ".keras"):
            with self.subTest(path=candidate):
                self.assertEqual(resumed_friendly_name(candidate), "triumphant_takahe")


if __name__ == "__main__":
    unittest.main()
