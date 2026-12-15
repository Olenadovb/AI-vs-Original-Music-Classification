#!/usr/bin/env python3
"""Restore the project's prepared data from a versioned Kaggle Dataset.

Run from the project root:
    pip install -r requirements.txt
    python scripts/download_prepared_data.py

To restore a specific dataset version, pass OWNER/DATASET/versions/N.

Upload individual files at the dataset root (not a ZIP). No raw audio is fetched.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = "olenadovbenchuk/ai-music-origin-precomputed-embeddings"
STEMS = ('sunocaps', 'aime', 'aime_extra', 'level4', 'haim', 'haim_extra')
REPS = ('clap', 'mert', 'muq')
REQUIRED = {
    'audio_analysis.csv', 'audio_metadata.csv', 'split_metadata.csv',
    'handcrafted_features_full.csv', 'ai_vs_real_full.csv',
    'haim09_group_map.csv', '09_extraction_versions.json',
} | {f'{rep}_embeddings_full.npz' for rep in REPS} | {
    f'musiccaps_{rep}_embeddings_full.npz' for rep in REPS
} | {f'{stem}_manifest.csv' for stem in STEMS} | {
    f'{stem}_{rep}_embeddings.npz' for stem in STEMS for rep in REPS
}
ADDITIONAL = {
    'level4_handcrafted_features.csv', 'musiccaps_handcrafted_features_full.csv',
    'musiccaps_download_status.csv',
    'pilot_metadata.csv', 'pilot_style_audit.csv', 'handcrafted_features.csv',
    'clap_embeddings.npz', 'mert_embeddings.npz', 'muq_embeddings.npz',
    'haim09_excluded.csv', 'haim09_failed_audio.csv', 'haim09_plan_settings.json',
    'level4_extraction_versions.json',
}


def sha256(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def restore(source: Path, destination: Path) -> None:
    """Copy recognized artifacts, refusing to overwrite differing local files."""
    missing = sorted(name for name in REQUIRED if not (source / name).is_file())
    if missing:
        raise FileNotFoundError('Missing prepared artifacts:\n' + '\n'.join(missing))
    names = sorted(name for name in REQUIRED | ADDITIONAL if (source / name).is_file())
    for name in names:
        incoming, local = source / name, destination / name
        if incoming.stat().st_size == 0:
            raise ValueError(f'Empty artifact: {incoming}')
        if local.exists() and (not local.is_file() or sha256(local) != sha256(incoming)):
            raise FileExistsError(f'Local artifact differs: {local}. Back it up first.')
    destination.mkdir(parents=True, exist_ok=True)
    for name in names:
        local = destination / name
        if not local.exists():
            shutil.copy2(source / name, local)
            print(f'Restored: {name}')
    absent = sorted(ADDITIONAL - set(names))
    if absent:
        print('Additional artifacts not present (some earlier analyses may need them):')
        print('\n'.join(absent))
    print(f'{len(names)} prepared artifacts available in {destination}')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        'dataset',
        nargs='?',
        default=DEFAULT_DATASET,
        help='Kaggle dataset handle (default: %(default)s). Add /versions/N to pin a version.',
    )
    args = parser.parse_args()
    import kagglehub

    source = Path(kagglehub.dataset_download(args.dataset))
    restore(source, PROJECT_ROOT / 'data' / 'interim')


if __name__ == '__main__':
    main()
