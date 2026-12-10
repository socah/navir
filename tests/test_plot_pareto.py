import json
import tempfile
import unittest
from pathlib import Path

from scripts.paper.plot_pareto import load_result, load_paper_baseline, load_paper_navir, load_auto_avsr, pareto_frontier, plot


class PlotParetoTest(unittest.TestCase):





    def test_load_result_converts_generated_reports(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            stats = directory / "stats.json"
            unseen = directory / "unseen.json"
            overlap = directory / "overlap.json"
            stats.write_text(json.dumps({"flops_per_sentence": 750_000_000, "parameters": 2_500_000}))
            unseen.write_text(json.dumps({"decoders": {"greedy": {"wer": 0.125}}}))
            overlap.write_text(json.dumps({"decoders": {"greedy": {"wer": 0.04}}}))

            result = load_result("model", stats, unseen, overlap, "greedy")

        self.assertEqual(result, {"flops": 0.75, "params": 2.5, "unseen": 12.5, "overlap": 4.0})

    def test_frontier_excludes_dominated_points(self):
        models = {
            "small": {"flops": 1.0, "unseen": 20.0},
            "balanced": {"flops": 2.0, "unseen": 10.0},
            "dominated": {"flops": 3.0, "unseen": 15.0},
            "accurate": {"flops": 4.0, "unseen": 5.0},
        }

        self.assertEqual(
            [name for _, _, name in pareto_frontier(models, "unseen")],
            ["small", "balanced", "accurate"],
        )


if __name__ == "__main__":
    unittest.main()
