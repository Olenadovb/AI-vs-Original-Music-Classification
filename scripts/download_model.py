"""Download the frozen 09b classifier from a Hugging Face model repository.

Example (from the project root):
    python scripts/download_model.py
    python scripts/download_model.py --revision COMMIT_HASH
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

DEFAULT_REPO_ID = "olenkadovb/ai-music-origin-classifier"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models" / "robustness09"
FILES = (
    "selected_pipeline09.joblib",
    "selected_pipeline09_environment.json",
)


def sha256(path: Path) -> str:
    """Compute a SHA-256 checksum without loading the entire file."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def copy_model_files(source_dir: Path, target_dir: Path) -> None:
    """Restore the model files without replacing different local artifacts."""
    for name in FILES:
        source = source_dir / name
        target = target_dir / name
        if not source.is_file():
            raise FileNotFoundError(f"Missing downloaded file: {source}")
        if target.exists() and sha256(source) != sha256(target):
            raise FileExistsError(f"Different local file already exists: {target}")

    target_dir.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        source = source_dir / name
        target = target_dir / name
        if target.exists():
            print(f"Already present: {target}")
            continue
        temporary = target.with_suffix(target.suffix + ".part")
        try:
            shutil.copyfile(source, temporary)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
        print(f"Saved: {target}")

    print("Model SHA-256:", sha256(target_dir / FILES[0]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "repo_id", nargs="?", default=DEFAULT_REPO_ID,
        help="Hugging Face model repository: OWNER/NAME (default: project model).",
    )
    parser.add_argument("--revision", default=None, help="Commit hash or tag (recommended).")
    args = parser.parse_args()

    from huggingface_hub import snapshot_download

    source_dir = Path(snapshot_download(
        repo_id=args.repo_id,
        repo_type="model",
        revision=args.revision,
        allow_patterns=list(FILES),
    ))
    copy_model_files(source_dir, MODEL_DIR)


if __name__ == "__main__":
    main()
