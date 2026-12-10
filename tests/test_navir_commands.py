import unittest
from pathlib import Path

from NAVIR_dataset.commands_parser import parse_commands_file
from NAVIR_dataset.parse_commands import normalize_sentence


ROOT = Path(__file__).resolve().parents[1]
NAVIR_DIR = ROOT / "NAVIR_dataset"


class NavirCommandGenerationTests(unittest.TestCase):
    def test_generated_commands_match_tracked_decoder_grammar(self):
        categories = parse_commands_file(NAVIR_DIR / "dataset_spoken_commands.txt")
        generated = [
            normalize_sentence(sentence)
            for items in categories.values()
            for _, sentence in items
        ]
        tracked = (NAVIR_DIR / "parsed_command_words_NAVIR.txt").read_text(
            encoding="utf-8"
        ).splitlines()
        self.assertEqual(len(generated), 183)
        self.assertEqual(generated, tracked)


if __name__ == "__main__":
    unittest.main()
