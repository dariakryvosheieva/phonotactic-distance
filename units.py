"""Collapsed HuBERT units for the English next-unit model.

facebook/hubert-base-ls960 was pretrained on English LibriSpeech. Frame
features come from transformer layer 6, the layer whose units track
phones. A 100-way k-means, fit on FLEURS English train, turns each frame
into a unit id. Consecutive repeats are removed, so a held phone is one
unit rather than one unit per 20 ms frame.

The wav2vec2 product quantizer is not used. It has 320 x 320 codes on the
waveform encoder, and those codes change almost every frame, so a next-unit
model is scoring encoder flicker. Its vocabulary is about 102,400 symbols.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
MODEL_ID = "facebook/hubert-base-ls960"
LAYER = 6
N_CLUSTERS = 100
SAMPLE_RATE = 16_000
CODEBOOK = f"hubert-layer{LAYER}-k{N_CLUSTERS}"
UNITS = ROOT / "data" / "units" / CODEBOOK
CENTROIDS = UNITS / "centroids.pt"
CHECKPOINT = ROOT / "trained" / "unit_model.hubert.pt"

# FLEURS configs for the languages in the lexicon experiment. FLEURS has no
# European Spanish and no Tibetan; Spanish is the Latin American split.
LANGUAGES = {
    "english": "en_us",
    "german": "de_de",
    "dutch": "nl_nl",
    "spanish": "es_419",
    "french": "fr_fr",
    "japanese": "ja_jp",
    "mandarin": "cmn_hans_cn",
}

# Train on English train, select the checkpoint on English validation, score
# every language on its test split.
EXTRACT = [("english", "train"), ("english", "validation")] + [
    (language, "test") for language in LANGUAGES
]


def cache_dir() -> None:
    root = ROOT / ".cache" / "huggingface"
    os.environ.setdefault("HF_HOME", str(root))
    os.environ.setdefault("HF_DATASETS_CACHE", str(root / "datasets"))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def recording_path(language: str, split: str) -> Path:
    return UNITS / f"{language}.{split}.tsv"


def collapse(unit_ids: list[int]) -> list[int]:
    collapsed: list[int] = []
    for unit_id in unit_ids:
        if not collapsed or unit_id != collapsed[-1]:
            collapsed.append(unit_id)
    return collapsed


def read_recordings(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    for row in rows:
        row["seconds"] = float(row["seconds"])
        row["frames"] = int(row["frames"])
    return rows


def write_recordings(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tsv.partial")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["clip_id", "seconds", "frames", "units"])
        for row in rows:
            writer.writerow([row["clip_id"], f"{row['seconds']:.3f}", row["frames"], row["units"]])
    temporary.replace(path)


def load_hubert():
    cache_dir()
    from transformers import AutoFeatureExtractor, HubertModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    extractor = AutoFeatureExtractor.from_pretrained(MODEL_ID)
    model = HubertModel.from_pretrained(MODEL_ID).to(device)
    model.eval()
    return model, extractor, device


def load_centroids() -> torch.Tensor:
    if not CENTROIDS.is_file():
        raise FileNotFoundError(f"no codebook at {CENTROIDS}; run extract_units.py first")
    blob = torch.load(CENTROIDS, map_location="cpu", weights_only=False)
    if blob.get("model_id") != MODEL_ID or int(blob.get("layer")) != LAYER:
        raise ValueError(f"codebook at {CENTROIDS} does not match {MODEL_ID} layer {LAYER}")
    return blob["centroids"].float()


@torch.inference_mode()
def frame_features(model, extractor, wave: np.ndarray, sample_rate: int, device: str) -> np.ndarray:
    """Return layer-6 features, one row per 20 ms frame."""
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"expected {SAMPLE_RATE} Hz audio, got {sample_rate}")
    if wave.ndim > 1:
        wave = np.asarray(wave, dtype=np.float32).mean(axis=-1)
    if wave.size == 0:
        return np.zeros((0, 1), dtype=np.float32)
    values = extractor(wave, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_values.to(device)
    hidden = model(values, output_hidden_states=True).hidden_states
    if len(hidden) <= LAYER:
        raise RuntimeError(f"{MODEL_ID} returned {len(hidden)} hidden states, need layer {LAYER}")
    return hidden[LAYER][0].detach().float().cpu().numpy()


def label_frames(features: np.ndarray, centroids: torch.Tensor) -> tuple[list[int], int]:
    """Return collapsed unit ids and the frame count before collapse."""
    if features.shape[0] == 0:
        return [], 0
    frames = torch.from_numpy(np.ascontiguousarray(features)).float()
    nearest = []
    for start in range(0, frames.shape[0], 4096):
        distance = torch.cdist(frames[start : start + 4096], centroids)
        nearest.append(distance.argmin(dim=1))
    ids = torch.cat(nearest).tolist()
    return collapse(ids), len(ids)


def fit_centroids(samples: np.ndarray, steps: int = 40) -> torch.Tensor:
    """Lloyd k-means. samples is [N, D]."""
    if samples.shape[0] < N_CLUSTERS:
        raise ValueError(f"need at least {N_CLUSTERS} frames to fit the codebook, got {samples.shape[0]}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    points = torch.from_numpy(np.ascontiguousarray(samples)).float().to(device)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(1337)
    choice = torch.randperm(points.shape[0], generator=generator)[:N_CLUSTERS]
    centroids = points[choice.to(device)].clone()
    counts = torch.zeros(N_CLUSTERS, dtype=torch.long, device=device)
    for step in range(steps):
        labels = []
        for start in range(0, points.shape[0], 8192):
            distance = torch.cdist(points[start : start + 8192], centroids)
            labels.append(distance.argmin(dim=1))
        labels = torch.cat(labels)
        counts.zero_()
        counts.scatter_add_(0, labels, torch.ones_like(labels))
        empty = (counts == 0).nonzero(as_tuple=True)[0]
        if len(empty):
            refill = torch.randint(0, points.shape[0], (len(empty),), device=device)
            centroids[empty] = points[refill]
        for cluster in range(N_CLUSTERS):
            members = labels == cluster
            if members.any():
                centroids[cluster] = points[members].mean(dim=0)
        if step == 0 or step == steps - 1 or len(empty):
            print(
                f"  k-means step {step:02d}  empty {int((counts == 0).sum())}  "
                f"smallest {int(counts.min())}  largest {int(counts.max())}",
                flush=True,
            )
    return centroids.detach().cpu()
