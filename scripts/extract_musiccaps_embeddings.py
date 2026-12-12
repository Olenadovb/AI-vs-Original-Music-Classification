from __future__ import annotations

import argparse
import os
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from tqdm.auto import tqdm


# ============================================================
# Paths and common settings
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
METADATA_PATH = INTERIM_DIR / "ai_vs_real_full.csv"

# Keep Hugging Face cache inside the project, as in the old notebook.
os.environ.setdefault(
    "HF_HOME",
    str(PROJECT_ROOT / ".cache" / "huggingface"),
)

TARGET_DURATION = 10.0

# Same models/settings as in 02-handcrafted-features-and-embeddings.ipynb
CLAP_MODEL_NAME = "laion/clap-htsat-unfused"

MERT_MODEL_NAME = "m-a-p/MERT-v1-95M"
MERT_TARGET_SR = 24_000
MERT_CHUNK_SECONDS = 5
MERT_DIM = 768

MUQ_MODEL_NAME = "OpenMuQ/MuQ-large-msd-iter"
MUQ_TARGET_SR = 24_000
MUQ_CHUNK_SECONDS = 5

CHECKPOINT_EVERY = 100


# ============================================================
# CLI
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Extract CLAP, MERT, or MuQ embeddings for clean real MusicCaps clips."
        )
    )

    parser.add_argument(
        "--model",
        choices=["clap", "mert", "muq"],
        required=True,
        help="Embedding model to use.",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "Optional number of clips for a smoke test. "
            "Example: --limit 10. If omitted, process all clean real clips."
        ),
    )

    parser.add_argument(
        "--recompute",
        action="store_true",
        help="Ignore an existing output/progress file and recompute from the start.",
    )

    return parser.parse_args()


# ============================================================
# Metadata
# ============================================================

def load_real_metadata(limit: int | None = None) -> pd.DataFrame:
    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Missing metadata file: {METADATA_PATH}\n"
            "Run the AI-vs-real notebook first and save ai_vs_real_full.csv."
        )

    df = pd.read_csv(
        METADATA_PATH,
        dtype={"track_id": str},
    )

    required = {"track_id", "path", "split", "label"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns in {METADATA_PATH.name}: {sorted(missing)}"
        )

    df = (
        df[df["label"] == "real"]
        .copy()
        .reset_index(drop=True)
    )

    # Keep only valid files. The cleaned ai_vs_real_full.csv should already
    # contain only valid pairs, but this gives an additional safety check.
    exists = df["path"].apply(lambda p: Path(p).exists())

    if not exists.all():
        missing_paths = df.loc[~exists, "path"].tolist()[:5]
        raise FileNotFoundError(
            "Some real MusicCaps files are missing. Examples:\n"
            + "\n".join(missing_paths)
        )

    if limit is not None:
        if limit <= 0:
            raise ValueError("--limit must be greater than 0.")
        df = df.head(min(limit, len(df))).copy()

    print(f"Real MusicCaps clips: {len(df)}")
    print("Split distribution:", df["split"].value_counts().to_dict())

    return df


# ============================================================
# Audio helpers
# ============================================================

def load_audio(path: str | Path):
    audio, sr = sf.read(
        path,
        dtype="float32",
        always_2d=False,
    )

    if audio.size == 0:
        raise ValueError(f"Empty audio file: {path}")

    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    return np.asarray(audio, dtype=np.float32), int(sr)


def preprocess_audio(
    audio: np.ndarray,
    sample_rate: int,
    target_duration: float = TARGET_DURATION,
):
    """
    Same preprocessing logic used in the old embedding notebook:
    trim/pad to 10 seconds and do not amplitude-normalize.
    """
    target_samples = int(sample_rate * target_duration)

    audio = np.asarray(audio, dtype=np.float32)
    audio = audio[:target_samples]

    if len(audio) < target_samples:
        audio = np.pad(
            audio,
            (0, target_samples - len(audio)),
        )

    return audio.astype(np.float32)


# ============================================================
# Output helpers
# ============================================================

def output_paths(model_name: str, limit: int | None):
    if limit is None:
        stem = f"musiccaps_{model_name}_embeddings_full"
    else:
        stem = f"musiccaps_{model_name}_embeddings_test{limit}"

    output_path = INTERIM_DIR / f"{stem}.npz"
    progress_path = INTERIM_DIR / f"{stem}.progress.npz"

    return output_path, progress_path


def metadata_arrays(df: pd.DataFrame):
    track_ids = df["track_id"].astype(str).to_numpy()
    generators = np.asarray(["real"] * len(df), dtype=str)
    splits = df["split"].astype(str).to_numpy()

    return track_ids, generators, splits


def validate_existing_output(
    output_path: Path,
    track_ids: np.ndarray,
    generators: np.ndarray,
    splits: np.ndarray,
):
    with np.load(output_path, allow_pickle=False) as saved:
        embeddings = np.asarray(saved["embeddings"], dtype=np.float32)

        if not np.array_equal(saved["track_ids"].astype(str), track_ids):
            raise ValueError("Stored track_ids do not match current metadata.")

        if not np.array_equal(saved["generators"].astype(str), generators):
            raise ValueError("Stored generators do not match current metadata.")

        if not np.array_equal(saved["splits"].astype(str), splits):
            raise ValueError("Stored splits do not match current metadata.")

        if not np.isfinite(embeddings).all():
            raise ValueError("Existing embeddings contain non-finite values.")

    return embeddings


# ============================================================
# CLAP
# ============================================================

def extract_clap(df: pd.DataFrame, output_path: Path):
    from transformers import ClapModel, ClapProcessor

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("CLAP device:", device)
    print("CLAP model:", CLAP_MODEL_NAME)

    processor = ClapProcessor.from_pretrained(CLAP_MODEL_NAME)

    model = (
        ClapModel
        .from_pretrained(CLAP_MODEL_NAME)
        .to(device)
        .eval()
    )

    target_sr = processor.feature_extractor.sampling_rate

    def extract_one(audio_path):
        audio, sr = load_audio(audio_path)

        audio = preprocess_audio(
            audio,
            sample_rate=sr,
            target_duration=TARGET_DURATION,
        )

        if sr != target_sr:
            audio = librosa.resample(
                audio,
                orig_sr=sr,
                target_sr=target_sr,
            )

        inputs = processor(
            audio=audio,
            sampling_rate=target_sr,
            return_tensors="pt",
        )

        inputs = {
            key: value.to(device)
            for key, value in inputs.items()
        }

        with torch.inference_mode():
            output = model.get_audio_features(**inputs)

        vector = (
            output.pooler_output
            .float()
            .cpu()
            .numpy()
            .squeeze(0)
            .astype(np.float32)
        )

        if vector.ndim != 1 or not np.isfinite(vector).all():
            raise ValueError(
                f"Invalid CLAP embedding shape/values: {vector.shape}"
            )

        return vector

    vectors = np.stack([
        extract_one(path)
        for path in tqdm(
            df["path"],
            desc="CLAP embeddings",
        )
    ])

    track_ids, generators, splits = metadata_arrays(df)

    np.savez_compressed(
        output_path,
        embeddings=vectors,
        track_ids=track_ids,
        generators=generators,
        splits=splits,
        model_name=np.array(CLAP_MODEL_NAME),
        pooling=np.array("CLAP get_audio_features pooler_output"),
    )

    print("Saved:", output_path)
    print("Shape:", vectors.shape)


# ============================================================
# MERT
# ============================================================

def extract_mert(
    df: pd.DataFrame,
    output_path: Path,
    progress_path: Path,
    recompute: bool,
):
    from transformers import AutoModel, Wav2Vec2FeatureExtractor

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("MERT device:", device)

    if device.type == "cpu":
        print("Warning: MERT extraction on CPU can be slow.")

    processor = Wav2Vec2FeatureExtractor.from_pretrained(
        MERT_MODEL_NAME
    )

    model = (
        AutoModel
        .from_pretrained(
            MERT_MODEL_NAME,
            trust_remote_code=True,
        )
        .to(device)
        .eval()
    )

    track_ids, generators, splits = metadata_arrays(df)

    def extract_one(audio_path):
        audio, sr = load_audio(audio_path)

        audio = preprocess_audio(
            audio,
            sample_rate=sr,
            target_duration=TARGET_DURATION,
        )

        if sr != MERT_TARGET_SR:
            audio = librosa.resample(
                np.asarray(audio, dtype=np.float32),
                orig_sr=sr,
                target_sr=MERT_TARGET_SR,
            )
        else:
            audio = np.asarray(audio, dtype=np.float32)

        target_samples = (
            2
            * MERT_CHUNK_SECONDS
            * MERT_TARGET_SR
        )

        audio = np.pad(
            audio[:target_samples],
            (
                0,
                max(
                    0,
                    target_samples - len(audio),
                ),
            ),
        )

        chunks = audio.reshape(
            2,
            MERT_CHUNK_SECONDS * MERT_TARGET_SR,
        )

        inputs = processor(
            [chunks[0], chunks[1]],
            sampling_rate=MERT_TARGET_SR,
            padding=True,
            return_tensors="pt",
        )

        inputs = {
            name: value.to(device)
            for name, value in inputs.items()
        }

        with torch.inference_mode():
            output = model(**inputs)

            feature = (
                output
                .last_hidden_state
                .mean(dim=1)
                .mean(dim=0)
            )

        vector = (
            feature
            .float()
            .cpu()
            .numpy()
            .astype(np.float32)
        )

        if (
            vector.shape != (MERT_DIM,)
            or not np.isfinite(vector).all()
        ):
            raise ValueError(
                f"Unexpected MERT embedding shape/values: {vector.shape}"
            )

        return vector

    vectors = np.empty(
        (len(df), MERT_DIM),
        dtype=np.float32,
    )

    start = 0

    if progress_path.exists() and not recompute:
        with np.load(
            progress_path,
            allow_pickle=False,
        ) as checkpoint:
            old_vectors = checkpoint["embeddings"]
            start = len(old_vectors)

            assert checkpoint["model_name"].item() == MERT_MODEL_NAME
            assert np.array_equal(
                checkpoint["track_ids"].astype(str),
                track_ids[:start],
            )
            assert np.array_equal(
                checkpoint["generators"].astype(str),
                generators[:start],
            )
            assert np.array_equal(
                checkpoint["splits"].astype(str),
                splits[:start],
            )
            assert old_vectors.shape == (
                start,
                MERT_DIM,
            )

            vectors[:start] = old_vectors

        print("Resuming MERT from:", start)

    for i in tqdm(
        range(start, len(df)),
        desc="MERT embeddings",
    ):
        vectors[i] = extract_one(
            df.iloc[i]["path"]
        )

        completed = i + 1

        if completed % CHECKPOINT_EVERY == 0:
            np.savez_compressed(
                progress_path,
                embeddings=vectors[:completed],
                track_ids=track_ids[:completed],
                generators=generators[:completed],
                splits=splits[:completed],
                model_name=np.array(MERT_MODEL_NAME),
            )

    np.savez_compressed(
        output_path,
        embeddings=vectors,
        track_ids=track_ids,
        generators=generators,
        splits=splits,
        model_name=np.array(MERT_MODEL_NAME),
        pooling=np.array(
            "mean(last-layer over frames) then mean(two 5s chunks)"
        ),
    )

    progress_path.unlink(missing_ok=True)

    print("Saved:", output_path)
    print("Shape:", vectors.shape)


# ============================================================
# MuQ
# ============================================================

def extract_muq(
    df: pd.DataFrame,
    output_path: Path,
    progress_path: Path,
    recompute: bool,
):
    from easydict import EasyDict
    from muq import MuQ

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("MuQ device:", device)

    if device.type == "cpu":
        print("Warning: MuQ-large extraction on CPU may be very slow.")

    model = (
        MuQ
        .from_pretrained(MUQ_MODEL_NAME)
        .to(device)
        .float()
        .eval()
    )

    # Same compatibility patches as in the original AI notebook.
    patched_configs = []

    for module_name, module in model.named_modules():
        for attr_name in ("config", "cfg"):
            config = getattr(
                module,
                attr_name,
                None,
            )

            if isinstance(config, EasyDict):
                if "_attn_implementation" not in config:
                    config._attn_implementation = "eager"
                    patched_configs.append(module_name)

    print("Patched MuQ configs:", patched_configs)

    updated_configs = []

    for module_name, module in model.named_modules():
        config = getattr(
            module,
            "config",
            None,
        )

        if isinstance(config, EasyDict):
            config.output_hidden_states = True
            updated_configs.append(module_name)

    print("Enabled hidden states for:", updated_configs)

    def extract_one(audio_path):
        audio, sr = load_audio(audio_path)

        audio = preprocess_audio(
            audio,
            sample_rate=sr,
            target_duration=TARGET_DURATION,
        )

        audio = np.asarray(
            audio,
            dtype=np.float32,
        )

        if sr != MUQ_TARGET_SR:
            audio = librosa.resample(
                audio,
                orig_sr=sr,
                target_sr=MUQ_TARGET_SR,
            )

        samples_per_chunk = (
            MUQ_CHUNK_SECONDS
            * MUQ_TARGET_SR
        )

        needed = 2 * samples_per_chunk

        audio = np.pad(
            audio[:needed],
            (
                0,
                max(
                    0,
                    needed - len(audio),
                ),
            ),
        )

        chunks = audio.reshape(
            2,
            samples_per_chunk,
        )

        wavs = torch.as_tensor(
            chunks,
            dtype=torch.float32,
            device=device,
        )

        with torch.inference_mode():
            output = model(
                wavs,
                output_hidden_states=True,
            )

            vector = (
                output
                .last_hidden_state
                .mean(dim=1)
                .mean(dim=0)
            )

        vector = (
            vector
            .float()
            .cpu()
            .numpy()
            .astype(np.float32)
        )

        if (
            vector.ndim != 1
            or not np.isfinite(vector).all()
        ):
            raise ValueError(
                f"Invalid MuQ embedding: {vector.shape}"
            )

        return vector

    track_ids, generators, splits = metadata_arrays(df)

    # Smoke extraction also determines MuQ output dimension.
    first_vector = extract_one(
        df.iloc[0]["path"]
    )

    muq_dim = len(first_vector)

    print("MuQ embedding dimension:", muq_dim)

    vectors = np.empty(
        (len(df), muq_dim),
        dtype=np.float32,
    )

    start = 0

    if progress_path.exists() and not recompute:
        with np.load(
            progress_path,
            allow_pickle=False,
        ) as checkpoint:
            old_vectors = checkpoint["embeddings"]
            start = len(old_vectors)

            assert checkpoint["model_name"].item() == MUQ_MODEL_NAME
            assert np.array_equal(
                checkpoint["track_ids"].astype(str),
                track_ids[:start],
            )
            assert np.array_equal(
                checkpoint["generators"].astype(str),
                generators[:start],
            )
            assert np.array_equal(
                checkpoint["splits"].astype(str),
                splits[:start],
            )

            if old_vectors.shape[1] != muq_dim:
                raise ValueError(
                    "Stored MuQ dimension does not match current model."
                )

            vectors[:start] = old_vectors

        print("Resuming MuQ from:", start)

    for i in tqdm(
        range(start, len(df)),
        desc="MuQ embeddings",
    ):
        if i == 0:
            vectors[i] = first_vector
        else:
            vectors[i] = extract_one(
                df.iloc[i]["path"]
            )

        completed = i + 1

        if completed % CHECKPOINT_EVERY == 0:
            np.savez_compressed(
                progress_path,
                embeddings=vectors[:completed],
                track_ids=track_ids[:completed],
                generators=generators[:completed],
                splits=splits[:completed],
                model_name=np.array(MUQ_MODEL_NAME),
            )

    np.savez_compressed(
        output_path,
        embeddings=vectors,
        track_ids=track_ids,
        generators=generators,
        splits=splits,
        model_name=np.array(MUQ_MODEL_NAME),
        pooling=np.array(
            "last-layer mean over frames, then mean over two 5s chunks"
        ),
    )

    progress_path.unlink(missing_ok=True)

    print("Saved:", output_path)
    print("Shape:", vectors.shape)


# ============================================================
# Main
# ============================================================

def main():
    args = parse_args()

    INTERIM_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = load_real_metadata(
        limit=args.limit
    )

    if df.empty:
        raise ValueError(
            "No real MusicCaps clips found."
        )

    output_path, progress_path = output_paths(
        args.model,
        args.limit,
    )

    track_ids, generators, splits = metadata_arrays(df)

    if args.recompute:
        output_path.unlink(missing_ok=True)
        progress_path.unlink(missing_ok=True)

    if output_path.exists() and not args.recompute:
        embeddings = validate_existing_output(
            output_path,
            track_ids,
            generators,
            splits,
        )

        print(
            "Complete output already exists:",
            output_path,
        )
        print("Shape:", embeddings.shape)
        return

    print("Model:", args.model)
    print("Output:", output_path)

    if args.model == "clap":
        extract_clap(
            df,
            output_path,
        )

    elif args.model == "mert":
        extract_mert(
            df,
            output_path,
            progress_path,
            args.recompute,
        )

    elif args.model == "muq":
        extract_muq(
            df,
            output_path,
            progress_path,
            args.recompute,
        )

    else:
        raise ValueError(
            f"Unsupported model: {args.model}"
        )


if __name__ == "__main__":
    main()
