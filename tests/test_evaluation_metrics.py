import tempfile
import unittest
from pathlib import Path

from utils.wer_metrics import (
    collapse_consecutive_duplicates,
    word_edit_distance,
    word_error_statistics,
)


class WordErrorStatisticsTests(unittest.TestCase):
    def test_corpus_and_macro_wer_are_distinct(self):
        statistics = word_error_statistics(
            ["one", "one two three four"],
            ["wrong", "one two three wrong"],
        )
        self.assertEqual(statistics["total_edits"], 2)
        self.assertEqual(statistics["total_reference_words"], 5)
        self.assertAlmostEqual(statistics["corpus_wer"], 0.4)
        self.assertAlmostEqual(statistics["mean_utterance_wer"], 0.625)

    def test_edit_distance_handles_insertions_deletions_and_substitutions(self):
        self.assertEqual(word_edit_distance("a b c", "a x c d"), 2)

    def test_consecutive_duplicates_are_collapsed_only_when_adjacent(self):
        self.assertEqual(collapse_consecutive_duplicates("a a b a a"), "a b a")



if __name__ == "__main__":
    unittest.main()
