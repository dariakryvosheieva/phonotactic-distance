#!/usr/bin/env python3
"""Write collapsed HuBERT units for the FLEURS splits this experiment uses.

The codebook is fit on frames from FLEURS English train, then every split
is labeled with it. English train is the training data for the next-unit
model. English validation is held out for checkpoint selection. Every
language, including English, is later scored on its test split.
"""

from __future__ import annotations

import argparse
import io

import numpy as np
import soundfile as sf
import torch
from datasets import Audio, load_dataset

from units import (
    CENTROIDS,
    CODEBOOK,
    EXTRACT,
    LANGUAGES,
    LAYER,
    MODEL_ID,
    N_CLUSTERS,
    SAMPLE_RATE,
    fit_centroids,
    frame_features,
    label_frames,
    load_centroids,
    load_hubert,
    recording_path,
    write_recordings,
)

FRAMES_PER_CLIP = 40


def read_wave(audio: dict) -> tuple:
    if audio.get("bytes"):
        data, sample_rate = sf.read(io.BytesIO(audio["bytes"]), dtype="float32", always_2d=True)
    elif audio.get("path"):
        data, sample_rate = sf.read(audio["path"], dtype="float32", always_2d=True)
    else:
        raise ValueError("recording has no audio bytes or path")
    return data.mean(axis=1), int(sample_rate)


def fleurs(language: str, split: str):
    print(f"loading FLEURS {LANGUAGES[language]} {split}", flush=True)
    dataset = load_dataset("google/fleurs", LANGUAGES[language], split=split)
    return dataset.cast_column("audio", Audio(decode=False))


def sample_english_frames(model, extractor, device: str) -> np.ndarray:
    dataset = fleurs("english", "train")
    rng = np.random.default_rng(1337)
    chosen = []
    for index, example in enumerate(dataset):
        wave, sample_rate = read_wave(example["audio"])
        features = frame_features(model, extractor, wave, sample_rate, device)
        if features.shape[0] == 0:
            continue
        take = min(FRAMES_PER_CLIP, features.shape[0])
        pick = rng.choice(features.shape[0], size=take, replace=False)
        chosen.append(features[pick])
        if index and index % 200 == 0:
            print(f"  sampled {index}/{len(dataset)}", flush=True)
    samples = np.concatenate(chosen, axis=0)
    print(f"codebook sample: {samples.shape[0]} frames, dimension {samples.shape[1]}", flush=True)
    return samples


def save_centroids(centroids: torch.Tensor) -> None:
    CENTROIDS.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"centroids": centroids, "model_id": MODEL_ID, "layer": LAYER, "clusters": N_CLUSTERS},
        CENTROIDS,
    )
    print(f"wrote {CENTROIDS}  {tuple(centroids.shape)}", flush=True)


def extract_split(model, extractor, device: str, centroids: torch.Tensor, language: str, split: str, force: bool) -> None:
    path = recording_path(language, split)
    if path.is_file() and not force:
        print(f"reusing {path}", flush=True)
        return
    dataset = fleurs(language, split)
    rows = []
    empty = 0
    for index, example in enumerate(dataset):
        wave, sample_rate = read_wave(example["audio"])
        if sample_rate != SAMPLE_RATE:
            raise SystemExit(f"{language} {example.get('id', index)} is {sample_rate} Hz, expected {SAMPLE_RATE}")
        features = frame_features(model, extractor, wave, sample_rate, device)
        unit_ids, frames = label_frames(features, centroids)
        if frames == 0 or not unit_ids:
            empty += 1
            continue
        rows.append({
            "clip_id": str(example.get("id", index)),
            "seconds": len(wave) / SAMPLE_RATE,
            "frames": frames,
            "units": " ".join(str(unit_id) for unit_id in unit_ids),
        })
        if index and index % 100 == 0:
            print(f"  {index}/{len(dataset)}", flush=True)
    if not rows:
        raise SystemExit(f"{language} {split}: no recordings could be labeled")
    write_recordings(path, rows)
    hours = sum(row["seconds"] for row in rows) / 3600
    mean_frames = sum(row["frames"] for row in rows) / len(rows)
    mean_units = sum(len(row["units"].split()) for row in rows) / len(rows)
    frames_per_unit = mean_frames / mean_units
    print(
        f"wrote {path}  recordings {len(rows)}  empty {empty}  hours {hours:.2f}  "
        f"mean frames {mean_frames:.0f}  mean units {mean_units:.0f}  "
        f"frames/unit {frames_per_unit:.2f}",
        flush=True,
    )
    if language == "english" and split == "train" and frames_per_unit < 2:
        raise SystemExit(
            f"english train has {frames_per_unit:.2f} frames/unit; "
            f"layer {LAYER} should hold a unit for several frames"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="refit the codebook and rewrite every split")
    args = parser.parse_args()
    model, extractor, device = load_hubert()
    print(f"{MODEL_ID} layer {LAYER} on {device}, codebook {CODEBOOK}", flush=True)
    if CENTROIDS.is_file() and not args.force:
        centroids = load_centroids()
        print(f"reusing {CENTROIDS} {tuple(centroids.shape)}", flush=True)
    else:
        samples = sample_english_frames(model, extractor, device)
        print(f"fitting {N_CLUSTERS} clusters", flush=True)
        centroids = fit_centroids(samples)
        save_centroids(centroids)
    for language, split in EXTRACT:
        extract_split(model, extractor, device, centroids, language, split, args.force)


if __name__ == "__main__":
    main()
