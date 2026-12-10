import argparse
from pathlib import Path
import re

try:
    from NAVIR_dataset.commands_parser import parse_commands_file
except ModuleNotFoundError:
    from commands_parser import parse_commands_file

def normalize_sentence(sentence: str) -> str:
    sentence = sentence.lower().replace('.', ' ')
    sentence = re.sub(r'\s+', ' ', sentence).strip()
    return sentence


def save_commands_words(categories, out_path: str):
    with open(out_path, 'w', encoding='utf-8') as out:
        for _, items in categories.items():
            for _, sentence in items:
                normalized = normalize_sentence(sentence)
                if normalized:
                    out.write(normalized + '\n')


def main(argv=None):
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Generate the NAVIR constrained-decoder grammar.")
    parser.add_argument(
        "--input",
        type=Path,
        default=script_dir / "dataset_spoken_commands.txt",
        help="Human-readable command specification.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=script_dir / "parsed_command_words_NAVIR.txt",
        help="Normalized one-command-per-line output.",
    )
    args = parser.parse_args(argv)

    categories = parse_commands_file(str(args.input))
    save_commands_words(categories, str(args.output))
    print(f"Saved normalized commands to {args.output}")


if __name__ == "__main__":
    main()
