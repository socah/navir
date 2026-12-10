"""Dependency-free word-error statistics shared by evaluation tools."""


def word_edit_distance(reference, prediction):
    """Return the Levenshtein distance between two whitespace-tokenized strings."""
    reference_words = reference.split()
    prediction_words = prediction.split()
    previous = list(range(len(prediction_words) + 1))
    for row, reference_word in enumerate(reference_words, start=1):
        current = [row]
        for column, prediction_word in enumerate(prediction_words, start=1):
            current.append(min(
                current[-1] + 1,
                previous[column] + 1,
                previous[column - 1] + (reference_word != prediction_word),
            ))
        previous = current
    return previous[-1]


def word_error_statistics(references, predictions):
    """Return corpus WER, macro utterance WER, and their underlying counts."""
    if len(references) != len(predictions):
        raise ValueError("references and predictions must have the same length")
    if not references:
        raise ValueError("at least one reference/prediction pair is required")

    utterance_wers = []
    total_edits = 0
    total_reference_words = 0
    for reference, prediction in zip(references, predictions):
        reference_words = len(reference.split())
        edits = word_edit_distance(reference, prediction)
        total_edits += edits
        total_reference_words += reference_words
        utterance_wers.append(edits / reference_words if reference_words else float(edits > 0))

    corpus_wer = (
        total_edits / total_reference_words
        if total_reference_words else float(total_edits > 0)
    )
    return {
        "corpus_wer": corpus_wer,
        "mean_utterance_wer": sum(utterance_wers) / len(utterance_wers),
        "utterance_wers": utterance_wers,
        "total_edits": total_edits,
        "total_reference_words": total_reference_words,
    }


def collapse_consecutive_duplicates(sentence):
    """Collapse adjacent duplicate words in a decoded sentence."""
    collapsed = []
    for word in sentence.split():
        if not collapsed or word != collapsed[-1]:
            collapsed.append(word)
    return " ".join(collapsed)
