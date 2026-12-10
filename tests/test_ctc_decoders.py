import unittest

import numpy as np

from utils.ctc_decoders import CTCPrefixBeamDecoder, greedy_ctc_decode


class CTCDecoderTests(unittest.TestCase):
    def setUp(self):
        self.blank = 2
        self.logits = np.array([
            [5, 0, 0], [5, 0, 0], [0, 0, 5], [5, 0, 0], [0, 5, 0],
        ], dtype=float)

    def test_greedy_ctc_preserves_blank_separated_repeat(self):
        self.assertEqual(greedy_ctc_decode(self.logits, self.blank).tokens, (0, 0, 1))

    def test_unconstrained_prefix_beam(self):
        result = CTCPrefixBeamDecoder(self.blank, beam_width=8).decode(self.logits)
        self.assertEqual(result.tokens, (0, 0, 1))

    def test_grammar_prefix_beam_and_fallback(self):
        result = CTCPrefixBeamDecoder(
            self.blank, beam_width=8, valid_sequences=[(0, 0, 1)]
        ).decode(self.logits)
        self.assertEqual(result.tokens, (0, 0, 1))
        self.assertFalse(result.fallback)

        incomplete = CTCPrefixBeamDecoder(
            self.blank, beam_width=4, valid_sequences=[(0, 1)]
        ).decode(np.array([[5, 0, 0]], dtype=float))
        self.assertEqual(incomplete.tokens, (0,))
        self.assertTrue(incomplete.fallback)


if __name__ == "__main__":
    unittest.main()
