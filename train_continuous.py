#!/usr/bin/env python3
"""Train an English phone model that predicts Hayes features, not a phone id.

The input is still the linear map of the current phone's features. The output
is a diagonal Gaussian over the next phone's 28 feature values, plus a
probability that the next symbol is the end of the word. A phone the model
never saw is scored by how close its feature vector is to that Gaussian, so
one-feature neighbors such as /a/ and /ɑ/ receive nearly the same score.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from class_model import load_score_module

ROOT = Path(__file__).resolve().parent
CLASS = ROOT.parent / "24.981-fa26" / "class6"
HAYES = CLASS / "features" / "HayesFeatures.txt"
DATA = ROOT / "data" / "english_nostress.txt"
OUT = ROOT / "trained" / "phon_model.continuous.pt"

# A string is one Hayes segment. A tuple is averaged.
# Diphthongs and the rhotacized vowel average the Hayes vectors of their parts.
# AH averages /ʌ/ and /ə/, because the stress-free ARPABET token covers both.
ARPABET_FEATURES = {
    "AA": "ɑ",
    "AE": "æ",
    "AH": ("ʌ", "ə"),
    "AO": "ɔ",
    "AW": ("a", "ʊ"),
    "AY": ("a", "ɪ"),
    "B": "b",
    "CH": "t͡ʃ",
    "D": "d",
    "DH": "ð",
    "EH": "ɛ",
    "ER": ("ə", "ɹ"),
    "EY": ("e", "ɪ"),
    "F": "f",
    "G": "ɡ",
    "HH": "h",
    "IH": "ɪ",
    "IY": "i",
    "JH": "d͡ʒ",
    "K": "k",
    "L": "l",
    "M": "m",
    "N": "n",
    "NG": "ŋ",
    "OW": ("o", "ʊ"),
    "OY": ("ɔ", "ɪ"),
    "P": "p",
    "R": "ɹ",
    "S": "s",
    "SH": "ʃ",
    "T": "t",
    "TH": "θ",
    "UH": "ʊ",
    "UW": "u",
    "V": "v",
    "W": "w",
    "Y": "j",
    "Z": "z",
    "ZH": "ʒ",
}


def feature_value(cell: str) -> float:
    cell = cell.strip().strip('"').strip(",")
    if cell in {"", "0"}:
        return 0.0
    if cell == "+":
        return 1.0
    if cell == "-":
        return -1.0
    raise ValueError(f"unrecognized feature value {cell!r}")


def load_hayes(path: Path) -> tuple[list[str], dict[str, list[float]]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle, delimiter="\t"))
    names = [name for name in rows[0] if name]
    chart = {}
    for row in rows[1:]:
        if not row or not row[0].strip():
            continue
        symbol = row[0].strip()
        cells = row[1 : 1 + len(names)]
        if len(cells) != len(names):
            raise ValueError(f"{symbol} has {len(cells)} features, expected {len(names)}")
        chart[symbol] = [feature_value(cell) for cell in cells]
    return names, chart


def resolve_symbol(chart: dict[str, list[float]], symbol: str) -> str:
    if symbol in chart:
        return symbol
    # Hayes writes the ash vowel with a character that is easy to confuse with æ.
    folded = {key.replace("ӕ", "æ"): key for key in chart}
    if symbol in folded:
        return folded[symbol]
    raise KeyError(symbol)


def bundle(chart: dict[str, list[float]], spec: str | tuple[str, ...]) -> list[float]:
    symbols = (spec,) if isinstance(spec, str) else spec
    vectors = [chart[resolve_symbol(chart, symbol)] for symbol in symbols]
    width = len(vectors[0])
    return [sum(vector[index] for vector in vectors) / len(vectors) for index in range(width)]


def load_words(path: Path, max_len: int) -> list[list[str]]:
    lines = [" ".join(line.split()) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    words = list(dict.fromkeys(lines))
    sequences = [word.split() for word in words if len(word.split()) + 2 <= max_len]
    print(f"entries: {len(words)}; kept {len(sequences)}")
    return sequences


def feature_matrix(vocabulary: list[str], chart: dict[str, list[float]]) -> tuple[torch.Tensor, torch.Tensor]:
    width = len(next(iter(chart.values())))
    matrix = []
    specials = []
    special_index = []
    for token in vocabulary:
        spec = ARPABET_FEATURES.get(token)
        if spec is None:
            matrix.append([0.0] * width)
            special_index.append(len(specials))
            specials.append(token)
        else:
            matrix.append(bundle(chart, spec))
            special_index.append(-1)
    return torch.tensor(matrix, dtype=torch.float), torch.tensor(special_index, dtype=torch.long)


class ContinuousModel(nn.Module):
    def __init__(self, gpt: nn.Module, n_features: int) -> None:
        super().__init__()
        self.gpt = gpt
        dimension = gpt.ln.normalized_shape[0]
        self.feat = nn.Linear(dimension, n_features)
        self.eos = nn.Linear(dimension, 1)
        self.log_var = nn.Parameter(torch.zeros(n_features))

    def hidden(self, inputs: torch.Tensor) -> torch.Tensor:
        table = self.gpt.token_table()
        states = self.gpt.drop(
            table[inputs] + self.gpt.pos(torch.arange(inputs.shape[1], device=inputs.device))
        )
        for block in self.gpt.blocks:
            states = block(states)
        return self.gpt.ln(states)

    def loss(self, inputs: torch.Tensor, targets: torch.Tensor, eos_id: int) -> torch.Tensor:
        states = self.hidden(inputs)
        predicted = self.feat(states)
        eos_logit = self.eos(states).squeeze(-1)
        valid = targets != -100
        phone = targets > eos_id
        eos_target = (targets == eos_id).to(predicted.dtype)
        end_loss = F.binary_cross_entropy_with_logits(eos_logit[valid], eos_target[valid])
        truth = self.gpt.features[targets.clamp(min=0)]
        error = predicted - truth
        precision = torch.exp(-self.log_var)
        gaussian = 0.5 * (error.square() * precision + self.log_var).sum(-1)
        denom = phone.sum().clamp(min=1)
        return end_loss + (gaussian * phone).sum() / denom


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=3000)
    args = parser.parse_args()
    random.seed(1337)
    torch.manual_seed(1337)
    device = "cpu"
    max_len, dimension, layers, heads, dropout = 40, 128, 4, 4, 0.2
    steps, batch, lr = args.steps, 128, 1e-3

    names, chart = load_hayes(HAYES)
    print(f"Hayes features: {len(names)} features, {len(chart)} segments")
    sequences = load_words(DATA, max_len)
    english = sorted({token for sequence in sequences for token in sequence})
    missing = [token for token in english if token not in ARPABET_FEATURES]
    if missing:
        raise SystemExit(f"no feature bundle for {missing}")
    vocabulary = ["<pad>", "<bos>", "<eos>", *english]
    print(f"vocab {len(vocabulary)} = 3 special + {len(english)} English")

    module = load_score_module()
    features, special_index = feature_matrix(vocabulary, chart)
    gpt = module.GPT(
        len(vocabulary), dimension, layers, heads, dropout, max_len,
        features, special_index, phone_residual=False,
    )
    model = ContinuousModel(gpt, features.shape[1]).to(device)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    print(f"parameters: {parameters:,}")
    stoi = {token: index for index, token in enumerate(vocabulary)}
    eos_id = stoi["<eos>"]

    def encode(sequence: list[str]) -> list[int]:
        ids = [stoi["<bos>"]] + [stoi[token] for token in sequence] + [eos_id]
        return ids + [0] * (max_len - len(ids))

    index = list(range(len(sequences)))
    random.shuffle(index)
    n_val = n_test = len(index) // 20
    train_i = index[n_val + n_test :]
    val_i, test_i = index[:n_val], index[n_val : n_val + n_test]
    make = lambda rows: torch.tensor([encode(sequences[i]) for i in rows], device=device)
    train, val, test = make(train_i), make(val_i), make(test_i)
    print(f"train {len(train)} / val {len(val)} / test {len(test)}")

    def batch_xy(data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        inputs, targets = data[:, :-1], data[:, 1:].clone()
        targets[targets == 0] = -100
        return inputs, targets

    @torch.no_grad()
    def evaluate(data: torch.Tensor) -> float:
        model.eval()
        total, count = 0.0, 0
        for start in range(0, len(data), 512):
            inputs, targets = batch_xy(data[start : start + 512])
            loss = model.loss(inputs, targets, eos_id)
            seen = (targets > eos_id).sum().item()
            total += loss.item() * seen
            count += seen
        model.train()
        return total / count

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1)
    best, best_state = 1e9, None
    model.train()
    for step in range(steps + 1):
        pace = lr * 0.5 * (1 + math.cos(math.pi * step / steps))
        for group in optimizer.param_groups:
            group["lr"] = pace
        inputs, targets = batch_xy(train[torch.randint(len(train), (batch,), device=device)])
        loss = model.loss(inputs, targets, eos_id)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 250 == 0 or step == steps:
            val_loss = evaluate(val)
            print(f"step {step:5d} | train {loss.item():.3f} | val {val_loss:.3f}", flush=True)
            if val_loss < best:
                best = val_loss
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    model.load_state_dict(best_state)
    test_loss = evaluate(test)
    print(f"\nbest val {best:.3f} | test {test_loss:.3f}")
    tightness = list(zip(names, model.log_var.detach().exp().sqrt().tolist()))
    tightness.sort(key=lambda item: item[1])
    print("tightest features:", ", ".join(f"{name} σ={sigma:.2f}" for name, sigma in tightness[:6]))
    print("loosest features:", ", ".join(f"{name} σ={sigma:.2f}" for name, sigma in tightness[-6:]))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": best_state,
            "itos": vocabulary,
            "feature_names": names,
            "args": {
                "dim": dimension,
                "layers": layers,
                "heads": heads,
                "dropout": dropout,
                "max_len": max_len,
                "seed": 1337,
                "features": str(HAYES),
            },
        },
        OUT,
    )
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
