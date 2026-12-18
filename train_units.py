#!/usr/bin/env python3
"""Train the next-unit model on FLEURS English train.

The transformer matches the stress-free phone LM: four layers, four heads,
dimension 128, dropout 0.2, tied embeddings. Its vocabulary is the HuBERT
codebook, 100 units plus the boundary tokens.

The checkpoint is the one with the lowest mean bits per unit on the FLEURS
English validation split. The test split is not used here.
"""

from __future__ import annotations

import math
import random

import torch
import torch.nn.functional as F

from class_model import load_score_module, score_lexicon
from units import CHECKPOINT, LANGUAGES, N_CLUSTERS, read_recordings, recording_path

LAYERS = 4
HEADS = 4
DIM = 128
DROPOUT = 0.2
STEPS = 3000
LR = 1e-3
TOKEN_BUDGET = 4096
SEED = 1337


def unit_lines(language: str, split: str) -> list[list[str]]:
    rows = read_recordings(recording_path(language, split))
    return [row["units"].split() for row in rows if row["units"].strip()]


def longest(lines: list[list[str]]) -> int:
    return max(len(tokens) for tokens in lines)


def sample_batch(sequences: list[list[int]], budget: int, rng: random.Random) -> list[list[int]]:
    batch: list[list[int]] = []
    cost = 0
    while cost < budget:
        sequence = sequences[rng.randrange(len(sequences))]
        length = len(sequence) - 1
        if batch and cost + length > budget:
            break
        batch.append(sequence)
        cost += length
        if length >= budget:
            break
    return batch


def batch_tensors(sequences: list[list[int]], device: str) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(len(sequence) for sequence in sequences) - 1
    inputs = torch.zeros(len(sequences), width, dtype=torch.long, device=device)
    targets = torch.full((len(sequences), width), -100, dtype=torch.long, device=device)
    for row, sequence in enumerate(sequences):
        length = len(sequence) - 1
        inputs[row, :length] = torch.tensor(sequence[:-1], device=device)
        targets[row, :length] = torch.tensor(sequence[1:], device=device)
    return inputs, targets


def main() -> None:
    random.seed(SEED)
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_codes = N_CLUSTERS

    train_lines = unit_lines("english", "train")
    valid_lines = unit_lines("english", "validation")
    scored_lines = [unit_lines(language, "test") for language in LANGUAGES]
    max_units = max(longest(train_lines), longest(valid_lines), *(longest(lines) for lines in scored_lines))
    max_len = max_units + 2
    itos = ["<pad>", "<bos>", "<eos>"] + [str(unit_id) for unit_id in range(n_codes)]
    stoi = {token: index for index, token in enumerate(itos)}
    train_ids = [[stoi["<bos>"], *[stoi[token] for token in tokens], stoi["<eos>"]] for tokens in train_lines]
    print(
        f"device {device}  vocab {len(itos)}  train {len(train_ids)}  "
        f"validation {len(valid_lines)}  max units {max_units}",
        flush=True,
    )

    module = load_score_module()
    model = module.GPT(len(itos), DIM, LAYERS, HEADS, DROPOUT, max_len).to(device)
    parameters = list({id(parameter): parameter for parameter in model.parameters()}.values())
    print(f"parameters {sum(parameter.numel() for parameter in parameters):,}", flush=True)
    optimizer = torch.optim.AdamW(parameters, lr=LR, weight_decay=0.1)
    rng = random.Random(SEED)
    best_bits = math.inf
    best_state = None

    def validation_bits() -> tuple[float, float]:
        model.eval()
        result = score_lexicon(model, stoi, valid_lines, max_len, device, 4, "english_validation")
        model.train()
        return result.mean_bits_per_token, result.token_cross_entropy_bits

    for step in range(STEPS + 1):
        learning_rate = LR * 0.5 * (1 + math.cos(math.pi * step / STEPS))
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        inputs, targets = batch_tensors(sample_batch(train_ids, TOKEN_BUDGET, rng), device)
        logits = model(inputs)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        if step % 250 == 0:
            mean_bits, pooled_bits = validation_bits()
            print(
                f"step {step:5d}  train {loss.item() / math.log(2):.3f} bits  "
                f"val mean {mean_bits:.3f}  val pooled {pooled_bits:.3f}",
                flush=True,
            )
            if mean_bits < best_bits:
                best_bits = mean_bits
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is None:
        raise SystemExit("no checkpoint was selected")
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": best_state,
        "itos": itos,
        "args": {
            "dim": DIM,
            "layers": LAYERS,
            "heads": HEADS,
            "dropout": DROPOUT,
            "max_len": max_len,
            "seed": SEED,
            "steps": STEPS,
            "model_id": "facebook/hubert-base-ls960",
            "layer": 6,
            "clusters": N_CLUSTERS,
        },
    }, CHECKPOINT)
    print(f"saved {CHECKPOINT}  best validation mean bits/unit {best_bits:.3f}", flush=True)


if __name__ == "__main__":
    main()
