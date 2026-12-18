#!/usr/bin/env python3
"""Score words by distance from the predicted Hayes features.

Reports the Albright and Hayes correlation, what the model predicts where
Spanish has /a e o/, and dictionary distances under the same feature loss.
"""

from __future__ import annotations

import csv
import math
import random
from pathlib import Path

import torch

from class_model import load_score_module
from train_continuous import (
    ARPABET_FEATURES,
    HAYES,
    OUT,
    ContinuousModel,
    bundle,
    feature_matrix,
    load_hayes,
    resolve_symbol,
)

ROOT = Path(__file__).resolve().parent
CLASS = ROOT.parent / "24.981-fa26" / "class6"
ITEMS = CLASS / "testing" / "AlbrightHayes2003.arpabet.txt"
LEXICONS = ROOT / "data" / "lexicons_hayes"
SUMMARY = ROOT / "data" / "lexicon_scores_continuous.tsv"
TARGET = "Z EY"
PROBE = ("english", "dutch", "japanese", "german", "french", "spanish")
REFERENCES = ("a", "ɑ", "æ", "ɨ", "e", "ɛ", "o", "ɔ")
BATCH = 512


def pearson(left: list[float], right: list[float]) -> float:
    mean_left = sum(left) / len(left)
    mean_right = sum(right) / len(right)
    centered_left = [value - mean_left for value in left]
    centered_right = [value - mean_right for value in right]
    denominator = math.sqrt(
        sum(value * value for value in centered_left) * sum(value * value for value in centered_right)
    )
    return sum(a * b for a, b in zip(centered_left, centered_right)) / denominator


def load_items() -> list[tuple[str, str, float]]:
    with ITEMS.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle, delimiter="\t"))
    header, body = rows[0], rows[1:]
    orthography = header.index("Orthog") if "Orthog" in header else 0
    rating = header.index("AH2003") if "AH2003" in header else 3
    arpabet = header.index("ARPABET") if "ARPABET" in header else 5
    return [(row[orthography], row[arpabet], float(row[rating])) for row in body if row and row[rating]]


def load_model():
    module = load_score_module()
    checkpoint = torch.load(OUT, map_location="cpu", weights_only=False)
    vocabulary, args, state = checkpoint["itos"], checkpoint["args"], checkpoint["model"]
    names, chart = load_hayes(HAYES)
    features, special_index = feature_matrix(vocabulary, chart)
    gpt = module.GPT(
        len(vocabulary), args["dim"], args["layers"], args["heads"], args["dropout"], args["max_len"],
        features, special_index, phone_residual=False,
    )
    model = ContinuousModel(gpt, features.shape[1])
    model.load_state_dict(state)
    model.eval()
    vectors = {token: bundle(chart, spec) for token, spec in ARPABET_FEATURES.items()}
    for symbol, vector in chart.items():
        vectors.setdefault(symbol, list(vector))
    return model, {token: index for index, token in enumerate(vocabulary)}, names, chart, vectors


def encode(lines: list[str], vectors: dict[str, list[float]], stoi: dict[str, int]):
    bos = stoi["<bos>"]
    eos = stoi["<eos>"]
    kept_ids = []
    kept_vectors = []
    skipped = 0
    width = len(next(iter(vectors.values())))
    for line in lines:
        tokens = line.split()
        if any(token not in vectors for token in tokens):
            skipped += 1
            continue
        kept_ids.append([bos, *[stoi.get(token, -1) for token in tokens], eos])
        # Input ids are only used when the token was an English training phone.
        # Foreign phones still need an input embedding: use their feature vector
        # through the same projection by storing the vector and a negative id.
        kept_vectors.append([vectors[token] for token in tokens])
        del width
    return kept_ids, kept_vectors, skipped


@torch.inference_mode()
def score_lines(model, stoi, vectors, lines: list[str]) -> tuple[float, int]:
    """Mean, over words, of the mean per-feature squared error of each phone."""
    bos_vec = None
    width = model.feat.out_features
    table = model.gpt.token_table().detach()
    # Build an input embedding for every token from its feature vector, using the
    # trained projection for phones and the trained special rows for boundaries.
    specials = {
        "<bos>": table[stoi["<bos>"]],
        "<eos>": table[stoi["<eos>"]],
    }
    encoded = []
    for line in lines:
        tokens = line.split()
        if any(token not in vectors for token in tokens):
            continue
        if len(tokens) > 38:
            continue
        encoded.append(tokens)
    if not encoded:
        raise ValueError("no lines")
    word_scores = []
    device_vec = lambda rows: model.gpt.proj(torch.tensor(rows, dtype=torch.float))
    for start in range(0, len(encoded), BATCH):
        batch = encoded[start : start + BATCH]
        length = max(len(tokens) for tokens in batch) + 1  # inputs exclude nothing; sequence is bos+phones
        seq = max(len(tokens) + 1 for tokens in batch)  # positions of inputs: bos + phones, predict phones + eos
        # inputs: bos + phones, length = n_phones + 1, targets = phones + eos
        inputs_emb = torch.zeros(len(batch), seq, table.shape[1])
        truth = torch.zeros(len(batch), seq, width)
        phone = torch.zeros(len(batch), seq, dtype=torch.bool)
        for row, tokens in enumerate(batch):
            rows = [vectors[token] for token in tokens]
            projected = device_vec(rows)
            inputs_emb[row, 0] = specials["<bos>"]
            inputs_emb[row, 1 : 1 + len(tokens)] = projected
            truth[row, : len(tokens)] = torch.tensor(rows, dtype=torch.float)
            phone[row, : len(tokens)] = True
        states = model.gpt.drop(inputs_emb + model.gpt.pos(torch.arange(seq)))
        for block in model.gpt.blocks:
            states = block(states)
        states = model.gpt.ln(states)
        predicted = model.feat(states)
        error = (predicted - truth).square().mean(-1)
        totals = (error * phone).sum(1)
        counts = phone.sum(1).clamp(min=1)
        word_scores.extend((totals / counts).tolist())
    del bos_vec, length
    return sum(word_scores) / len(word_scores), len(word_scores)


@torch.inference_mode()
def vowel_probe(model, stoi, vectors, chart, names, language: str, limit: int = 8000) -> None:
    path = LEXICONS / f"{language}.txt"
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) > limit:
        lines = random.Random(1337).sample(lines, limit)
    table = model.gpt.token_table().detach()
    bos = table[stoi["<bos>"]]
    symbols = list(chart)
    matrix = torch.tensor([chart[symbol] for symbol in symbols], dtype=torch.float)
    refs = {
        symbol: torch.tensor(chart[resolve_symbol(chart, symbol)], dtype=torch.float) for symbol in REFERENCES
    }
    nearest = {phone: {} for phone in ("a", "e", "o")}
    distance = {phone: {ref: [0.0, 0] for ref in REFERENCES} for phone in ("a", "e", "o")}
    where = {phone: {"initial": [0.0, 0], "medial": [0.0, 0], "last": [0.0, 0]} for phone in ("a", "e", "o")}
    for start in range(0, len(lines), BATCH):
        batch = []
        for line in lines[start : start + BATCH]:
            tokens = line.split()
            if tokens and all(token in vectors for token in tokens) and len(tokens) <= 38:
                batch.append(tokens)
        if not batch:
            continue
        seq = max(len(tokens) + 1 for tokens in batch)
        inputs_emb = torch.zeros(len(batch), seq, table.shape[1])
        for row, tokens in enumerate(batch):
            inputs_emb[row, 0] = bos
            inputs_emb[row, 1 : 1 + len(tokens)] = model.gpt.proj(torch.tensor([vectors[token] for token in tokens], dtype=torch.float))
        states = model.gpt.drop(inputs_emb + model.gpt.pos(torch.arange(seq)))
        for block in model.gpt.blocks:
            states = block(states)
        predicted = model.feat(model.gpt.ln(states))
        for row, tokens in enumerate(batch):
            for pos, token in enumerate(tokens):
                if token not in distance:
                    continue
                guess = predicted[row, pos]
                place = "initial" if pos == 0 else ("last" if pos == len(tokens) - 1 else "medial")
                own = (guess - refs[token]).square().mean().item()
                where[token][place][0] += own
                where[token][place][1] += 1
                for ref, vector in refs.items():
                    distance[token][ref][0] += (guess - vector).square().mean().item()
                    distance[token][ref][1] += 1
                gaps = (guess - matrix).square().mean(-1)
                symbol = symbols[int(gaps.argmin())]
                nearest[token][symbol] = nearest[token].get(symbol, 0) + 1
    print(f"\n{language}")
    for phone in ("a", "e", "o"):
        ranked = sorted(nearest[phone].items(), key=lambda item: item[1], reverse=True)[:5]
        shown = ", ".join(f"{symbol} {count}" for symbol, count in ranked)
        refs_shown = ", ".join(
            f"{ref} {distance[phone][ref][0] / distance[phone][ref][1]:.3f}"
            for ref in REFERENCES
            if distance[phone][ref][1]
        )
        print(f"  target {phone}: nearest {shown}")
        print(f"    mse to {refs_shown}")
        places = ", ".join(
            f"{place} {total / count:.3f} (n={count})"
            for place, (total, count) in where[phone].items()
            if count
        )
        print(f"    by position: {places}")
    del names


def ah2003(model, stoi, vectors) -> None:
    items = load_items()
    means = []
    table = model.gpt.token_table().detach()
    bos = table[stoi["<bos>"]]
    for _orthography, arpabet, _rating in items:
        tokens = arpabet.split()
        rows = [vectors[token] for token in tokens]
        inputs = torch.zeros(1, len(tokens) + 1, table.shape[1])
        inputs[0, 0] = bos
        inputs[0, 1:] = model.gpt.proj(torch.tensor(rows, dtype=torch.float))
        states = model.gpt.drop(inputs + model.gpt.pos(torch.arange(inputs.shape[1])))
        for block in model.gpt.blocks:
            states = block(states)
        predicted = model.feat(model.gpt.ln(states))[0, : len(tokens)]
        truth = torch.tensor(rows, dtype=torch.float)
        means.append((predicted - truth).square().mean().item())
    ratings = [rating for _orthography, _arpabet, rating in items]
    order = sorted(range(len(items)), key=lambda index: means[index], reverse=True)
    target_index = next(index for index, item in enumerate(items) if " ".join(item[1].split()) == TARGET)
    rank = order.index(target_index) + 1
    print(
        f"features continuous: n={len(items)}  mse r={pearson(means, ratings):+.3f}  "
        f"{TARGET} mse={means[target_index]:.3f} rank {rank}/{len(items)} from least English-like"
    )
    worst = ", ".join(f"{items[index][0]} {means[index]:.3f}" for index in order[:5])
    print(f"  five highest mse: {worst}")


def score_languages(model, stoi, vectors) -> None:
    rows = []
    print("\nlanguage\tkept_lines\tmean_feature_mse")
    for path in sorted(LEXICONS.glob("*.txt")):
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        mean, kept = score_lines(model, stoi, vectors, lines)
        rows.append((path.stem, len(lines), kept, mean))
        print(f"{path.stem}\t{kept}\t{mean:.4f}", flush=True)
    with SUMMARY.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["language", "lines", "scored", "mean_feature_mse"])
        writer.writerows(rows)
    print(f"wrote {SUMMARY}")


def main() -> None:
    random.seed(1337)
    torch.manual_seed(1337)
    model, stoi, names, chart, vectors = load_model()
    ah2003(model, stoi, vectors)
    for language in PROBE:
        vowel_probe(model, stoi, vectors, chart, names, language)
    score_languages(model, stoi, vectors)


if __name__ == "__main__":
    main()
