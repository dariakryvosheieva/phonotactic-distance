"""The class phone transformer, and next-symbol scoring in bits.

The GPT class lives in the class scorer. The continuous-feature model uses
that class with a Gaussian head over Hayes features. The HuBERT model uses
it to predict the next collapsed unit. A sequence score is the mean, over
symbols, of the negative log probability of the next symbol.
"""

from __future__ import annotations

import importlib.util
import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

CLASS_SCORE = (
    Path(__file__).resolve().parent.parent
    / "24.981-fa26"
    / "class6"
    / "trained"
    / "score.py"
)


def load_score_module():
    spec = importlib.util.spec_from_file_location("class6_score", CLASS_SCORE)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"class scoring script not found: {CLASS_SCORE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@dataclass
class WordScore:
    transcription: str
    nll_bits: float
    bits_per_token: float
    predicted_tokens: int


@dataclass
class LexiconScore:
    name: str
    scored: list[WordScore]
    n_oov: int
    n_too_long: int
    n_empty: int
    oov_examples: list[str]

    @property
    def n_input(self) -> int:
        return len(self.scored) + self.n_oov + self.n_too_long + self.n_empty

    @property
    def mean_bits_per_token(self) -> float:
        return sum(word.bits_per_token for word in self.scored) / len(self.scored)

    @property
    def token_cross_entropy_bits(self) -> float:
        bits = sum(word.nll_bits for word in self.scored)
        tokens = sum(word.predicted_tokens for word in self.scored)
        return bits / tokens


@torch.inference_mode()
def score_lexicon(
    model,
    token_to_id: dict[str, int],
    lines: list[list[str]],
    max_len: int,
    device: str,
    batch_size: int,
    name: str,
) -> LexiconScore:
    bos, eos = token_to_id["<bos>"], token_to_id["<eos>"]
    pending: list[tuple[str, list[int]]] = []
    n_oov = n_too_long = n_empty = 0
    oov_examples: list[str] = []
    scored: list[WordScore] = []

    def flush() -> None:
        if not pending:
            return
        width = max(len(token_ids) for _, token_ids in pending) - 1
        inputs = torch.zeros(len(pending), width, dtype=torch.long, device=device)
        targets = torch.full((len(pending), width), -100, dtype=torch.long, device=device)
        for row, (_, token_ids) in enumerate(pending):
            length = len(token_ids) - 1
            inputs[row, :length] = torch.tensor(token_ids[:-1], device=device)
            targets[row, :length] = torch.tensor(token_ids[1:], device=device)
        log_probabilities = F.log_softmax(model(inputs), dim=-1)
        for row, (transcription, token_ids) in enumerate(pending):
            length = len(token_ids) - 1
            nll_nats = -log_probabilities[row, :length].gather(
                1, targets[row, :length, None]
            ).sum().item()
            nll_bits = nll_nats / math.log(2)
            scored.append(WordScore(transcription, nll_bits, nll_bits / length, length))
        pending.clear()

    for tokens in lines:
        if not tokens:
            n_empty += 1
            continue
        unknown = sorted(set(tokens) - token_to_id.keys())
        if unknown:
            n_oov += 1
            if len(oov_examples) < 8:
                oov_examples.append(" ".join(tokens) + f"  [{', '.join(unknown)}]")
            continue
        token_ids = [bos, *[token_to_id[token] for token in tokens], eos]
        if len(token_ids) > max_len:
            n_too_long += 1
            continue
        pending.append((" ".join(tokens), token_ids))
        if len(pending) >= batch_size:
            flush()
    flush()
    if not scored:
        raise ValueError(f"{name}: no in-vocabulary words to score")
    return LexiconScore(name, scored, n_oov, n_too_long, n_empty, oov_examples)
