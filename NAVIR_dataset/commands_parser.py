import re
from itertools import product


def _parse_command_numbers(line: str):
    """Parse command number line like '159' or '151, 152'."""
    text = line.strip()
    if not re.fullmatch(r"\d+(?:\s*,\s*\d+)*", text):
        return None
    return [int(part.strip()) for part in text.split(',')]


def _expand_sentence_variants(sentence: str, expected_count: int):
    """Expand slash variants in a sentence, e.g. 'home/start' -> ['home', 'start'] variants."""
    sentence = sentence.strip()
    if expected_count <= 1 or '/' not in sentence:
        return [sentence]

    slash_tokens = re.findall(r"\b[\w-]+(?:/[\w-]+)+\b", sentence)
    if not slash_tokens:
        return [sentence] * expected_count

    options = [token.split('/') for token in slash_tokens]
    variants = []
    for choice in product(*options):
        variant = sentence
        for token, replacement in zip(slash_tokens, choice):
            variant = variant.replace(token, replacement, 1)
        variants.append(variant)

    if len(variants) == expected_count:
        return variants
    if len(variants) > expected_count:
        return variants[:expected_count]

    if not variants:
        return [sentence] * expected_count

    padded = list(variants)
    while len(padded) < expected_count:
        padded.append(variants[-1])
    return padded


def parse_commands_file(path: str):
    """Parse dataset_spoken_commands.txt into mapping: category -> list of (num, sentence)."""
    categories = {}
    current_cat = None

    with open(path, encoding='utf-8') as f:
        lines = [line.rstrip() for line in f]

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue

        # Category header like '1. Move the [object] into the [location]'
        if re.match(r'^\d+\.', line):
            current_cat = line
            categories.setdefault(current_cat, [])
            i += 1
            continue

        # Command id line like '159' or '151, 152'
        nums = _parse_command_numbers(line)
        if nums is not None:
            j = i + 1
            tokens = []
            while j < len(lines) and len(tokens) < 3:
                token = lines[j].strip()
                if token:
                    tokens.append(token)
                j += 1

            if len(tokens) >= 3:
                sentence = tokens[2]
            elif tokens:
                sentence = tokens[-1]
            else:
                sentence = ""

            if current_cat is None:
                current_cat = "default"
                categories.setdefault(current_cat, [])

            sentence_variants = _expand_sentence_variants(sentence, len(nums))
            for num, variant in zip(nums, sentence_variants):
                categories[current_cat].append((num, variant))

            i = j
            continue

        i += 1

    return categories
