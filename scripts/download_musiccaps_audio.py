from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MUSICCAPS_DIR = PROJECT_ROOT / "data" / "raw" / "musiccaps"
AUDIO_DIR = MUSICCAPS_DIR / "audio"
METADATA_PATH = MUSICCAPS_DIR / "musiccaps_metadata.csv"

STATUS_PATH = PROJECT_ROOT / "data" / "interim" / "musiccaps_download_status.csv"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Download MusicCaps audio segments from YouTube."
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "Maximum number of MusicCaps rows to process. "
            "Example: --limit 100. "
            "If omitted, process the full dataset."
        ),
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used when selecting a limited subset.",
    )

    parser.add_argument(
        "--sample-rate",
        type=int,
        default=16000,
        help="Output WAV sample rate.",
    )

    return parser.parse_args()


def prepare_directories():
    MUSICCAPS_DIR.mkdir(parents=True, exist_ok=True)
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)


def load_musiccaps_metadata() -> pd.DataFrame:
    if METADATA_PATH.exists():
        print(f"Loading cached metadata: {METADATA_PATH}")
        return pd.read_csv(METADATA_PATH)

    print("Downloading MusicCaps metadata from Hugging Face...")

    dataset = load_dataset(
        "google/MusicCaps",
        split="train",
    )

    df = dataset.to_pandas()

    df.to_csv(
        METADATA_PATH,
        index=False,
    )

    print(f"Saved metadata to: {METADATA_PATH}")
    return df


def choose_rows(
    df: pd.DataFrame,
    limit: int | None,
    seed: int,
) -> pd.DataFrame:

    if limit is None:
        print(f"Processing full MusicCaps dataset: {len(df)} rows")
        return df.copy()

    if limit <= 0:
        raise ValueError("--limit must be greater than 0")

    limit = min(limit, len(df))

    print(f"Selecting {limit} random MusicCaps rows")

    return (
        df.sample(
            n=limit,
            random_state=seed,
        )
        .reset_index(drop=True)
    )


def run_command(command: list[str]):
    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip())

    return result


def download_clip(
    ytid: str,
    start_s: float,
    end_s: float,
    sample_rate: int,
) -> Path:

    output_path = AUDIO_DIR / f"{ytid}.wav"

    if output_path.exists():
        return output_path

    youtube_url = f"https://www.youtube.com/watch?v={ytid}"

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_dir = Path(tmp_dir)

        raw_template = str(
            tmp_dir / f"{ytid}.%(ext)s"
        )

        download_command = [
            "yt-dlp",
            "--no-playlist",
            "-f",
            "bestaudio/best",
            "-o",
            raw_template,
            youtube_url,
        ]

        run_command(download_command)

        downloaded_files = list(tmp_dir.glob(f"{ytid}.*"))

        if not downloaded_files:
            raise RuntimeError("yt-dlp did not produce an audio file")

        input_path = downloaded_files[0]

        duration = float(end_s) - float(start_s)

        ffmpeg_command = [
            "ffmpeg",
            "-y",
            "-ss",
            str(start_s),
            "-i",
            str(input_path),
            "-t",
            str(duration),
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            str(output_path),
        ]

        run_command(ffmpeg_command)

    return output_path


def load_previous_status() -> pd.DataFrame:
    if STATUS_PATH.exists():
        return pd.read_csv(STATUS_PATH)

    return pd.DataFrame(
        columns=[
            "ytid",
            "start_s",
            "end_s",
            "status",
            "path",
            "error",
        ]
    )


def save_status(rows: list[dict]):
    status_df = pd.DataFrame(rows)

    status_df.to_csv(
        STATUS_PATH,
        index=False,
    )


def main():
    args = parse_args()

    prepare_directories()

    metadata_df = load_musiccaps_metadata()

    required_columns = {
        "ytid",
        "start_s",
        "end_s",
    }

    missing_columns = required_columns - set(metadata_df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required metadata columns: {missing_columns}"
        )

    selected_df = choose_rows(
        metadata_df,
        limit=args.limit,
        seed=args.seed,
    )

    previous_status = load_previous_status()

    status_by_id = {}

    if not previous_status.empty:
        status_by_id = (
            previous_status
            .drop_duplicates("ytid", keep="last")
            .set_index("ytid")
            .to_dict("index")
        )

    results = []

    for row in tqdm(
        selected_df.itertuples(index=False),
        total=len(selected_df),
        desc="Downloading MusicCaps",
    ):

        ytid = str(row.ytid)

        previous = status_by_id.get(ytid)

        output_path = AUDIO_DIR / f"{ytid}.wav"

        if (
            previous
            and previous.get("status") == "success"
            and output_path.exists()
        ):
            results.append(
                {
                    "ytid": ytid,
                    "start_s": row.start_s,
                    "end_s": row.end_s,
                    "status": "success",
                    "path": str(output_path),
                    "error": "",
                }
            )
            continue

        try:
            path = download_clip(
                ytid=ytid,
                start_s=row.start_s,
                end_s=row.end_s,
                sample_rate=args.sample_rate,
            )

            results.append(
                {
                    "ytid": ytid,
                    "start_s": row.start_s,
                    "end_s": row.end_s,
                    "status": "success",
                    "path": str(path),
                    "error": "",
                }
            )

        except Exception as exc:
            results.append(
                {
                    "ytid": ytid,
                    "start_s": row.start_s,
                    "end_s": row.end_s,
                    "status": "failed",
                    "path": "",
                    "error": str(exc),
                }
            )

        save_status(results)

    save_status(results)

    status_df = pd.DataFrame(results)

    n_success = (status_df["status"] == "success").sum()
    n_failed = (status_df["status"] == "failed").sum()

    print()
    print("Download finished")
    print(f"Requested: {len(status_df)}")
    print(f"Success:   {n_success}")
    print(f"Failed:    {n_failed}")
    print(f"Audio dir: {AUDIO_DIR}")
    print(f"Status:    {STATUS_PATH}")


if __name__ == "__main__":
    main()