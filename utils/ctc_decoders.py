"""Numerically stable CTC decoders for controlled decoder ablations."""

from dataclasses import dataclass
import math
import time

import numpy as np


def _logadd(*values):
    values = [value for value in values if value != -math.inf]
    if not values:
        return -math.inf
    maximum = max(values)
    return maximum + math.log(sum(math.exp(value - maximum) for value in values))


def log_softmax(logits):
    logits = np.asarray(logits, dtype=np.float64)
    maximum = np.max(logits, axis=-1, keepdims=True)
    shifted = logits - maximum
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


@dataclass
class DecodeResult:
    tokens: tuple
    score: float
    latency_ms: float
    fallback: bool = False


def greedy_ctc_decode(logits, blank_index):
    """Collapse repeated path labels before removing CTC blanks."""
    started = time.perf_counter()
    path = np.argmax(logits, axis=-1).tolist()
    tokens, previous = [], None
    for token in path:
        token = int(token)
        if token != previous and token != blank_index:
            tokens.append(token)
        previous = token
    return DecodeResult(
        tuple(tokens), float(np.sum(np.max(log_softmax(logits), axis=-1))),
        (time.perf_counter() - started) * 1000.0,
    )


class CTCPrefixBeamDecoder:
    def __init__(self, blank_index, beam_width=16, token_beam_size=None, valid_sequences=None):
        self.blank_index = int(blank_index)
        self.beam_width = int(beam_width)
        self.token_beam_size = None if token_beam_size is None else int(token_beam_size)
        self.valid_sequences = None if valid_sequences is None else {
            tuple(int(token) for token in sequence) for sequence in valid_sequences
        }
        self.valid_prefixes = None
        if self.valid_sequences is not None:
            self.valid_prefixes = {tuple()}
            for sequence in self.valid_sequences:
                self.valid_prefixes.update(sequence[:length] for length in range(1, len(sequence) + 1))

    def decode(self, logits):
        started = time.perf_counter()
        beams = {tuple(): (0.0, -math.inf)}
        for timestep in log_softmax(logits):
            if self.token_beam_size is None or self.token_beam_size >= len(timestep):
                candidates = list(range(len(timestep)))
            else:
                candidates = np.argpartition(timestep, -self.token_beam_size)[-self.token_beam_size:].tolist()
                if self.blank_index not in candidates:
                    candidates.append(self.blank_index)
            next_beams = {}

            def update(prefix, blank=-math.inf, nonblank=-math.inf):
                old_blank, old_nonblank = next_beams.get(prefix, (-math.inf, -math.inf))
                next_beams[prefix] = (_logadd(old_blank, blank), _logadd(old_nonblank, nonblank))

            for prefix, (blank_score, nonblank_score) in beams.items():
                total = _logadd(blank_score, nonblank_score)
                update(prefix, blank=total + float(timestep[self.blank_index]))
                for token in candidates:
                    token = int(token)
                    if token == self.blank_index:
                        continue
                    extended = prefix + (token,)
                    extension_allowed = self.valid_prefixes is None or extended in self.valid_prefixes
                    token_score = float(timestep[token])
                    if prefix and token == prefix[-1]:
                        update(prefix, nonblank=nonblank_score + token_score)
                        if extension_allowed:
                            update(extended, nonblank=blank_score + token_score)
                    elif extension_allowed:
                        update(extended, nonblank=total + token_score)
            ranked = sorted(next_beams.items(), key=lambda item: _logadd(*item[1]), reverse=True)
            beams = dict(ranked[:self.beam_width])

        fallback = False
        if self.valid_sequences is None:
            prefix, scores = max(beams.items(), key=lambda item: _logadd(*item[1]))
        else:
            terminal = [(prefix, scores) for prefix, scores in beams.items() if prefix in self.valid_sequences]
            if terminal:
                prefix, scores = max(terminal, key=lambda item: _logadd(*item[1]))
            else:
                # Do not fabricate an acoustically unscored grammar suffix.
                fallback = True
                prefix, scores = max(beams.items(), key=lambda item: _logadd(*item[1]))
        return DecodeResult(
            prefix, float(_logadd(*scores)), (time.perf_counter() - started) * 1000.0, fallback
        )


def load_grammar(path, word_to_index):
    sequences = []
    with open(path, "r", encoding="utf-8") as grammar_file:
        for line in grammar_file:
            words = line.strip().split()
            if not words:
                continue
            unknown = [word for word in words if word not in word_to_index]
            if unknown:
                raise ValueError(f"Grammar contains unknown words: {unknown}")
            sequences.append(tuple(word_to_index[word] for word in words))
    if not sequences:
        raise ValueError(f"No valid sequences found in grammar: {path}")
    return sequences
