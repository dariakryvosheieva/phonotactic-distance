#!/usr/bin/env python3
"""Distance from English as mean bits per HuBERT unit.

Each FLEURS test recording is a sequence of collapsed layer-6 units.
The next-unit model, trained on the FLEURS English train split, assigns
a probability to every next unit, including the final end-of-recording
token. A recording's bits per unit is that negative log probability
divided by the number of predicted tokens, the same average used for a
dictionary word. The distance is the unweighted mean of those values
over recordings. Lower is closer to English.

English is the FLEURS English test split, held out from training and from
checkpoint selection. The other languages are the test split of the same
collection. Spanish is es_419; FLEURS has no European Spanish and no Tibetan.
"""

from __future__ import annotations

import csv

import torch

from class_model import load_score_module, score_lexicon
from units import CHECKPOINT, LANGUAGES, ROOT, read_recordings, recording_path

SUMMARY = ROOT / "data" / "unit_scores_hubert.tsv"
PER_RECORDING = ROOT / "data" / "unit_recording_scores_hubert.tsv"


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    module = load_score_module()
    checkpoint = module.load_checkpoint(CHECKPOINT, device)
    vocabulary, model_args, state = checkpoint["itos"], checkpoint["args"], checkpoint["model"]
    model = module.GPT(
        len(vocabulary),
        model_args["dim"],
        model_args["layers"],
        model_args["heads"],
        model_args["dropout"],
        model_args["max_len"],
    ).to(device)
    model.load_state_dict(state)
    model.eval()
    token_to_id = {token: index for index, token in enumerate(vocabulary)}

    summaries = []
    recorded = []
    for language in LANGUAGES:
        rows = [row for row in read_recordings(recording_path(language, "test")) if row["units"].strip()]
        lines = [row["units"].split() for row in rows]
        print(f"scoring {language} ({len(lines)} recordings)", flush=True)
        result = score_lexicon(model, token_to_id, lines, model_args["max_len"], device, 4, language)
        if result.n_oov or result.n_too_long or result.n_empty or len(result.scored) != len(rows):
            raise SystemExit(
                f"{language}: scored {len(result.scored)} of {len(rows)}, "
                f"oov {result.n_oov} {result.oov_examples}, too long {result.n_too_long}, empty {result.n_empty}"
            )
        hours = sum(row["seconds"] for row in rows) / 3600
        mean_frames = sum(row["frames"] for row in rows) / len(rows)
        mean_units = sum(len(line) for line in lines) / len(lines)
        summaries.append({
            "language": language,
            "fleurs": LANGUAGES[language],
            "recordings": len(rows),
            "hours": hours,
            "mean_frames": mean_frames,
            "mean_units": mean_units,
            "mean_bits_per_unit": result.mean_bits_per_token,
            "pooled_bits_per_unit": result.token_cross_entropy_bits,
        })
        for row, word in zip(rows, result.scored):
            recorded.append((language, row["clip_id"], word.predicted_tokens, word.nll_bits, word.bits_per_token))
        print(
            f"  mean bits/unit {result.mean_bits_per_token:.3f}  "
            f"pooled {result.token_cross_entropy_bits:.3f}",
            flush=True,
        )

    with SUMMARY.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow([
            "language", "fleurs", "recordings", "hours", "mean_frames", "mean_units",
            "mean_bits_per_unit", "pooled_bits_per_unit",
        ])
        for row in summaries:
            writer.writerow([
                row["language"], row["fleurs"], row["recordings"], f"{row['hours']:.3f}",
                f"{row['mean_frames']:.1f}", f"{row['mean_units']:.1f}",
                f"{row['mean_bits_per_unit']:.3f}", f"{row['pooled_bits_per_unit']:.3f}",
            ])
    with PER_RECORDING.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["language", "clip_id", "predicted_tokens", "nll_bits", "bits_per_unit"])
        for language, clip_id, predicted, nll_bits, bits_per_unit in recorded:
            writer.writerow([language, clip_id, predicted, f"{nll_bits:.6f}", f"{bits_per_unit:.6f}"])

    baseline = summaries[0]["mean_bits_per_unit"]
    print("\nlanguage\tmean_bits_per_unit\tdelta_vs_english\tpooled_bits_per_unit\trecordings")
    for row in summaries:
        delta = row["mean_bits_per_unit"] - baseline
        print(
            f"{row['language']}\t{row['mean_bits_per_unit']:.3f}\t{delta:+.3f}\t"
            f"{row['pooled_bits_per_unit']:.3f}\t{row['recordings']}"
        )
    print(f"\nwrote {SUMMARY}")


if __name__ == "__main__":
    main()
