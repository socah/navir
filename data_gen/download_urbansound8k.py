import argparse
from pathlib import Path


def download_urbansound8k(data_home=None, validate=True):
    import soundata
    import urllib.request  # noqa: F401 - soundata expects this submodule to be loaded

    dataset = soundata.initialize(
        "urbansound8k",
        data_home=str(Path(data_home).expanduser().resolve()) if data_home else None,
    )
    dataset.download()
    if validate:
        dataset.validate()
    return dataset


def build_parser():
    parser = argparse.ArgumentParser(description="Download and validate UrbanSound8K.")
    parser.add_argument("--data-home", help="Optional soundata storage directory.")
    parser.add_argument("--no-validate", action="store_true", help="Skip soundata validation.")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    download_urbansound8k(args.data_home, validate=not args.no_validate)


if __name__ == "__main__":
    main()
