"""Extract CLAP, MERT, MuQ or handcrafted features for clips listed in a manifest.

Reuses the settings and extraction functions of ``extract_musiccaps_embeddings.py``
(used by notebook 05) without modifying it, so the vectors are computed exactly as for
FakeMusicCaps and MusicCaps: trim/pad to 10 s, resample to the model rate, CLAP pooler
output, MERT/MuQ last layer averaged over frames and over two 5 s chunks. Handcrafted
features use ``ai_music_origin`` as in notebook 02.

Only the input list and the output names differ:
  --metadata   manifest CSV with columns track_id, generator, split, path
               (path relative to the project root or absolute)
  --stem       prefix of the output files in data/interim, e.g. ``level4`` gives
               data/interim/level4_muq_embeddings.npz

Examples:
  python scripts/extract_new_generator_embeddings.py --audio-dir data/raw/hackathon/audio/level4 \
      --metadata data/interim/level4_manifest.csv --stem level4 --model muq --limit 10
  python scripts/extract_new_generator_embeddings.py --metadata data/interim/level4_manifest.csv \
      --stem level4 --model handcrafted
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_DIR.parent
for extra_path in (SCRIPTS_DIR, PROJECT_ROOT / "src"):
    if str(extra_path) not in sys.path:
        sys.path.insert(0, str(extra_path))

import extract_musiccaps_embeddings as base
INTERIM_DIR = base.INTERIM_DIR
REQUIRED_COLUMNS = {"track_id", "generator", "split", "path"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", choices=["clap", "mert", "muq", "handcrafted"], required=True)
    parser.add_argument("--metadata", required=True, type=Path,
                        help="Manifest CSV with track_id, generator, split, path.")
    parser.add_argument("--stem", required=True,
                        help="Output prefix in data/interim, e.g. 'level4'.")
    parser.add_argument("--audio-dir", type=Path, default=None,
                        help="Optional: (re)write the manifest from <audio-dir>/<generator>/<track_id>.wav.")
    parser.add_argument("--split-name", default="level4",
                        help="Split label written to a manifest built with --audio-dir.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Only the first N clips (smoke test / timing); output gets a _testN suffix.")
    parser.add_argument("--recompute", action="store_true",
                        help="Ignore an existing output/progress file and recompute.")
    return parser.parse_args()


def project_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def write_manifest_from_folders(audio_dir: Path, manifest_path: Path, split_name: str) -> None:
    rows = [
        {
            "track_id": wav.stem,
            "generator": generator_dir.name,
            "split": split_name,
            "path": wav.relative_to(PROJECT_ROOT).as_posix(),
        }
        for generator_dir in sorted(p for p in audio_dir.iterdir() if p.is_dir())
        for wav in sorted(generator_dir.glob("*.wav"))
    ]
    if not rows:
        raise FileNotFoundError(f"No <generator>/*.wav files under {audio_dir}")
    manifest = pd.DataFrame(rows)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path, index=False)
    print(f"Wrote manifest {manifest_path} ({len(manifest)} clips):",
        manifest["generator"].value_counts().sort_index().to_dict())


def load_manifest(manifest_path: Path, limit: int | None) -> pd.DataFrame:
    df = pd.read_csv(manifest_path, dtype={"track_id": str, "generator": str, "split": str})
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"{manifest_path.name} is missing columns {sorted(missing)}")
    if df[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError("Manifest contains empty values")
    if df.duplicated(["track_id", "generator"]).any():
        raise ValueError("Duplicate (track_id, generator) in manifest")
    df["path"] = [str(project_path(Path(p))) for p in df["path"]]
    absent = [p for p in df["path"] if not Path(p).is_file()]
    if absent:
        raise FileNotFoundError(f"{len(absent)} audio files are missing, e.g. {absent[0]}")
    if limit is not None:
        if limit <= 0:
            raise ValueError("--limit must be greater than 0")
        df = df.head(limit).copy()
    print("Clips:", len(df), "| per generator:", df["generator"].value_counts().sort_index().to_dict())
    return df.reset_index(drop=True)


def metadata_arrays(df: pd.DataFrame):
    """Replacement for base.metadata_arrays: keep the manifest's generator labels.

    Plain unicode arrays (not object arrays), so the .npz loads with allow_pickle=False.
    """
    return (np.asarray(df["track_id"], dtype=str),
            np.asarray(df["generator"], dtype=str),
            np.asarray(df["split"], dtype=str))


def output_paths(stem: str, model: str, limit: int | None):
    suffix = "" if limit is None else f"_test{limit}"
    if model == "handcrafted":
        return INTERIM_DIR / f"{stem}_handcrafted_features{suffix}.csv", None
    name = f"{stem}_{model}_embeddings{suffix}"
    return INTERIM_DIR / f"{name}.npz", INTERIM_DIR / f"{name}.progress.npz"


def extract_handcrafted(df: pd.DataFrame, output_path: Path) -> None:
    """Same steps as notebook 02: load, trim/pad to 10 s without normalisation, 36 features."""
    from tqdm.auto import tqdm

    from ai_music_origin.data import load_audio, preprocess_audio
    from ai_music_origin.features import extract_handcrafted_features

    rows = []
    for row in tqdm(df.itertuples(), total=len(df), desc="Handcrafted features"):
        audio, sr = load_audio(row.path)
        processed = preprocess_audio(audio, sr, target_duration=10.0, normalize=False)
        features = extract_handcrafted_features(processed, sr)
        features.update(track_id=row.track_id, generator=row.generator, split=row.split)
        rows.append(features)
    out = pd.DataFrame(rows)
    if out.shape[1] != 36 + 3:
        raise ValueError(f"Expected 36 handcrafted features, got {out.shape[1] - 3}")
    out.to_csv(output_path, index=False)
    print("Saved:", output_path, "| shape:", out.shape)


def patch_clap_for_transformers4() -> None:
    """Make base.extract_clap work with transformers 4.x without editing the base script.

    The base script (like notebook 02) reads ``model.get_audio_features(...).pooler_output``,
    the transformers 5 return type. In transformers 4.x the same method returns the projected
    audio embedding as a plain tensor, so it is wrapped in an object with ``pooler_output``.
    """
    from types import SimpleNamespace

    import torch
    from transformers import ClapModel

    original = ClapModel.get_audio_features
    if getattr(original, "_pooler_output_compat", False):
        return

    def get_audio_features(self, *args, **kwargs):
        output = original(self, *args, **kwargs)
        return SimpleNamespace(pooler_output=output) if isinstance(output, torch.Tensor) else output

    get_audio_features._pooler_output_compat = True
    ClapModel.get_audio_features = get_audio_features


def main():
    args = parse_args()
    manifest_path = project_path(args.metadata)
    if args.audio_dir is not None:
        write_manifest_from_folders(project_path(args.audio_dir), manifest_path, args.split_name)

    df = load_manifest(manifest_path, args.limit)
    output_path, progress_path = output_paths(args.stem, args.model, args.limit)
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)

    if args.recompute:
        output_path.unlink(missing_ok=True)
        if progress_path is not None:
            progress_path.unlink(missing_ok=True)
    if output_path.exists():
        print("Complete output already exists (use --recompute to redo):", output_path)
        return

    base.metadata_arrays = metadata_arrays

    print("Model:", args.model, "| output:", output_path)
    tic = time.perf_counter()
    if args.model == "handcrafted":
        extract_handcrafted(df, output_path)
    elif args.model == "clap":
        patch_clap_for_transformers4()
        base.extract_clap(df, output_path)
    elif args.model == "mert":
        base.extract_mert(df, output_path, progress_path, args.recompute)
    else:
        base.extract_muq(df, output_path, progress_path, args.recompute)
    elapsed = time.perf_counter() - tic
    print(f"Total time: {elapsed:.1f}s for {len(df)} clips "
          f"({elapsed / len(df):.2f}s per clip, including model loading)")


if __name__ == "__main__":
    main()
