import unittest

from scripts.paper.compute_auto_avsr_stats import estimate


class AutoAVSRStatsTest(unittest.TestCase):
    def test_pinned_reference_architecture(self):
        stats = estimate()
        self.assertEqual(stats["parameters"], 250411442)
        self.assertEqual(stats["flops_per_sentence_lower_bound"], 75048589824)
        self.assertAlmostEqual(stats["ann_energy_per_sentence_mj_lower_bound"], 138.8398911744)
        self.assertEqual(stats["decoder_steps"], 12)
        self.assertEqual(stats["flops_per_sentence"], 90023244288)
        self.assertAlmostEqual(stats["ann_energy_per_sentence_mj"], 166.5430019328)
        self.assertEqual(stats["input_shape"], [1, 75, 1, 88, 88])
        self.assertEqual(stats["vocabulary_size"], 5049)
        self.assertEqual(stats["wer_percent"], 66.53)
        self.assertIn("no GRID fine-tuning", stats["wer_protocol"])

    def test_parameters_and_compute_include_decoder(self):
        stats = estimate()
        self.assertEqual(stats["parameters"], stats["encoder_ctc_parameters"] + stats["attention_decoder_parameters"])
        self.assertGreater(stats["attention_decoder_parameters"], 60_000_000)
        self.assertEqual(stats["components"][-1]["macs"], 7487327232)
        macs = sum(row["macs"] for row in stats["components"])
        self.assertEqual(macs, stats["encoder_ctc_macs"] + stats["attention_decoder_macs"])
        self.assertEqual(2 * macs, stats["flops_per_sentence"])
        self.assertAlmostEqual(macs * 3.7e-9, stats["ann_energy_per_sentence_mj"])

    def test_decoder_matches_released_incremental_projection_work(self):
        for steps in (1, 6, 12, 24):
            d, f, t, v = 768, 3072, 75, 5049
            expected = 0
            for prefix in range(1, steps + 1):
                self_attention = (2 + 2 * prefix) * d**2 + 2 * prefix * d
                cross_attention = (2 + 2 * t) * d**2 + 2 * t * d
                expected += 6 * (self_attention + cross_attention + 2 * d * f) + d * v
            self.assertEqual(estimate(decoder_steps=steps)["attention_decoder_macs"], expected)

    def test_decoder_length_changes_compute_not_parameters(self):
        short, long = estimate(decoder_steps=6), estimate(decoder_steps=24)
        self.assertEqual(short["parameters"], long["parameters"])
        self.assertEqual(short["encoder_ctc_macs"], long["encoder_ctc_macs"])
        self.assertGreater(long["flops_per_sentence"], short["flops_per_sentence"])

    def test_attention_cost_grows_faster_than_frame_count(self):
        short, long = estimate(frames=75), estimate(frames=150)
        self.assertEqual(short["parameters"], long["parameters"])
        self.assertGreater(long["macs_per_sentence_lower_bound"], 2 * short["macs_per_sentence_lower_bound"])

    def test_invalid_dimensions_fail(self):
        with self.assertRaises(ValueError):
            estimate(frames=0)
        with self.assertRaises(ValueError):
            estimate(decoder_steps=0)


if __name__ == "__main__":
    unittest.main()
