"""Lightweight helpers for the packed labels used by sentence-level CTC."""

import numpy as np


def extract_reference_tokens(label_row):
    values = label_row.numpy() if hasattr(label_row, "numpy") else label_row
    values = np.asarray(values)
    sequence_length = max(0, min(int(values[-2]), len(values) - 2))
    return [str(int(token)) for token in values[:-2][:sequence_length]]


def extract_logit_length(label_row, default_time_dim):
    values = label_row.numpy() if hasattr(label_row, "numpy") else label_row
    length = int(np.asarray(values)[-1])
    return max(0, min(length, int(default_time_dim)))
