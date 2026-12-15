# Data card

This file describes the datasets used in the project, their sources, terms of use, preprocessing, and organization.

Raw audio is not stored in this repository. Prepared metadata, splits, features, embeddings and manifests are available separately on Kaggle. See the [main README](../README.md) for the models and results.

## Sources

| Dataset | Source | License / terms |
|---|---|---|
| FakeMusicCaps v2 (2025) | [Zenodo](https://zenodo.org/records/15063698) | Publicly available; an explicit dataset license has not been confirmed |
| MusicCaps | [Hugging Face](https://huggingface.co/datasets/google/MusicCaps) | CC BY-SA 4.0 for the published dataset metadata; original audio subject to its own rights |
| SunoCaps | [Kaggle](https://www.kaggle.com/datasets/miguelcivit/sunocaps) | CC BY-SA 4.0 |
| AIME | [Hugging Face](https://huggingface.co/datasets/disco-eth/AIME) | CC BY 4.0 for generated audio; separate licenses for real tracks and description tags |
| HAIM | [Hugging Face](https://huggingface.co/datasets/mippia/HAIM) | CC BY-NC 4.0 for audio and third-party data, subject to source-specific terms |
| Echoes | [Hugging Face](https://huggingface.co/datasets/Octavian97/Echoes) | CC BY-SA 4.0 |
| Level 4 | Course/hackathon-provided evaluation data (`audio/level4/`) | Source-specific terms; redistribution permission not confirmed |

Check the original dataset pages and licenses before using or sharing the data and embeddings.

## Dataset descriptions
### FakeMusicCaps

FakeMusicCaps is the primary dataset used for acoustic feature analysis, generator attribution, closed-set classification, and leave-one-generator-out experiments.

- 27,605 audio clips.
- 5,521 unique MusicCaps prompts.
- Five balanced generator classes, with 5,521 clips per generator.
- WAV, mono, 16 kHz, 32-bit floating-point audio.

Generators:

- AudioLDM2 (`audioldm2`)
- MusicGen Medium (`MusicGen_medium`)
- MusicLDM (`musicldm`)
- Mustango (`mustango`)
- Stable Audio Open (`stable_audio_open`)

Each prompt has five generated versions, allowing comparisons between generators under shared musical descriptions.

### MusicCaps

MusicCaps contains 5,521 descriptions of human-made music associated with 10-second YouTube excerpts.

We use its captions and metadata to annotate FakeMusicCaps and its original audio excerpts to construct the binary AI vs Real dataset.

After downloading and filtering the original audio, 5,210 real clips were retained. Each real clip was paired with one generated FakeMusicCaps clip sharing the same `track_id`, resulting in a balanced dataset of 10,420 samples.

### SunoCaps

SunoCaps contains 256 AI-generated tracks based on 64 MusicCaps entries, with four generated versions per entry.

It is used to evaluate generalization to Suno, a generator absent from the original FakeMusicCaps training data.

### AIME

The AI Music Evaluation Dataset contains 6,000 generated tracks from 12 models and services, together with 500 human-made MTG-Jamendo tracks.

Selected subsets are used for external evaluation, including commercial generators such as Suno and Udio. The original evaluation subset and the expanded AIME subset are maintained separately. AIME samples are not used for model training or development.

### HAIM

The Human-AI Music Dataset contains music associated with different stages and degrees of AI involvement in music production.

The selected sources include:

- MTG-Jamendo (real music)
- ACE-Step 1.5
- MusicGen
- Lyria Pro 3

HAIM is used to expand the binary AI vs Real training dataset and evaluate model robustness. The final model uses 2,792 additional HAIM training samples: 846 from the initial subset and 1,946 from the expanded subset.

Lyria Pro 3 is used only for testing. The additional HAIM generators do not introduce new classes to the attribution classifier.

### Level4 evaluation set

Level4 is a separate external evaluation set containing 183 audio clips from three generators:

| Generator | Clips |
|---|---:|
| ACE-Step 1.5 | 61 |
| SA3 Medium | 61 |
| YuE 2 | 61 |

It is used exclusively for external generalization testing and is not included in training, hyperparameter tuning, or model selection.

### Echoes

Echoes is a music deepfake detection dataset containing 4,468 AI-generated tracks from 12 generation systems.

Its generated tracks are semantically aligned with reference human-made music.

We use 1,200 AI-generated clips for external evaluation, with 100 clips per generator. Duplicate audio entries are removed, and distinct reference groups are selected within each generator.

Eight generator families are treated as unseen. Since the selected subset contains only AI-generated music, it is used to measure AI detection and unknown generator recall, not overall binary accuracy.

## Data acquisition and reproduction

The project supports two approaches to data acquisition: using precomputed data artifacts or reproducing the preprocessing and feature extraction workflow from the original datasets.

### Option 1: Precomputed data (recommended)

To facilitate reproducibility and avoid computationally expensive feature extraction, prepared data artifacts are available on Kaggle:

**[AI Music Origin Precomputed Embeddings](https://www.kaggle.com/datasets/olenadovbenchuk/ai-music-origin-precomputed-embeddings)**

The dataset includes:

- Dataset metadata and predefined train/validation/test splits.
- Handcrafted acoustic features.
- Precomputed CLAP, MERT, and MuQ embeddings.
- External dataset manifests.
- HAIM training-data expansion artifacts and group assignments.
- Feature extraction environment metadata.

To download and restore the prepared data, run the following commands from the project root:

```
pip install -r requirements.txt
```
Download the prepared data:
```
python scripts/download_prepared_data.py
```

The script downloads the specified dataset version, validates the required artifacts, and copies them into `data/interim/` without overwriting differing local files.

Using precomputed artifacts is recommended for reproducing the classification, feature fusion, open-set detection, and generalization experiments without repeating embedding extraction.

Original audio recordings are not included. Experiments involving raw audio analysis or audio transformations require additional audio acquisition.

### Option 2: Reproduction from original datasets

The original datasets can be obtained from the sources listed above. The following sections describe the available data acquisition and preparation procedures.

### FakeMusicCaps and MusicCaps metadata

From the project root:

```bash
python scripts/download_data.py
```

The script downloads `FakeMusicCaps.zip`, verifies its MD5 checksum (`db418dc95ab7dc378a55f29d6021fd66`), and downloads `musiccaps-public.csv`.

Extract the archive into the following structure:

```text
data/raw/
├── FakeMusicCaps.zip
├── musiccaps-public.csv
└── fakemusiccaps/
    ├── MusicGen_medium/
    ├── audioldm2/
    ├── musicldm/
    ├── mustango/
    └── stable_audio_open/
```

The archive also contains a `__MACOSX` directory, which is ignored.

### Additional datasets

Original MusicCaps audio excerpts are retrieved separately using the corresponding YouTube identifiers and timestamps.

SunoCaps, AIME, HAIM, and Echoes are obtained from their respective dataset sources.

Additional metadata, dataset subsets, and pretrained audio embeddings are prepared using the corresponding notebooks and scripts.

## Preprocessing

The standard analysis unit is a 10-second audio clip.

For the main FakeMusicCaps experiments:

- Audio is loaded as mono at 16 kHz.
- Clips are trimmed or zero-padded to exactly 10 seconds.
- Amplitude normalization is not applied by default.

For pretrained audio encoders, audio is resampled according to the requirements of the corresponding encoder.

External datasets may require additional preprocessing because of differences in audio duration, encoding, sampling rate, and channel count.

Robustness experiments additionally evaluate the effects of audio transformations and technical distribution shifts.

## License and terms of use

The MIT license covers the project code, not third-party data. The original dataset licenses and terms still apply to audio, metadata and potentially to derived files such as embeddings and model artifacts.

- The license of FakeMusicCaps v2 and permission to redistribute Level 4 have not been confirmed. Public access does not mean that the data can be freely redistributed.
- MusicCaps metadata is under CC BY-SA 4.0; original recordings may have different rights.
- AIME generated audio is under CC BY 4.0. MTG-Jamendo tracks have individual licenses, and description tags are under CC BY-NC-SA 4.0.
- HAIM has non-commercial and source-specific restrictions.

We do not redistribute raw audio through the repository. The project is intended for research and education. Check the source terms before sharing prepared data or models.


## Data splits

### FakeMusicCaps

The main dataset is divided into training, validation, and test sets using a 70 / 15 / 15 group-aware split with random seed 42.

All five generated versions of the same prompt are assigned to the same split.

The preparation script checks class balance and prevents shared captions from appearing across splits.

| Split | Prompts | Audio clips |
|---|---:|---:|
| Train | 3,864 | 19,320 |
| Validation | 828 | 4,140 |
| Test | 829 | 4,145 |
| **Total** | **5,521** | **27,605** |

Splits are prepared using:

```bash
python scripts/prepare_dataset.py
```

Existing splits are reused by default. Rebuilding the splits requires the `--resplit` flag.

A balanced pilot subset of 600 prompts (3,000 clips) is also available for preliminary experiments.

### AI vs Real

Real and generated clips sharing the same `track_id` are assigned to the same split.

| Split | Real | AI-generated | Total |
|---|---:|---:|---:|
| Train | 3,629 | 3,629 | 7,258 |
| Validation | 788 | 788 | 1,576 |
| Test | 793 | 793 | 1,586 |
| **Total** | **5,210** | **5,210** | **10,420** |

### Final pipeline (09b)

The final pipeline uses the five original AI generator classes and the available real MusicCaps clips. This is different from the balanced AI vs Real dataset above.

| Original test cohort | Clips |
|---|---:|
| AI-generated | 4,075 |
| Real | 780 |
| **Total** | **4,855** |

The total differs from earlier experiments because we combine real and AI clips and remove samples with detected ID or caption overlap with selected external datasets. The exact rows are defined by the manifests and the 09b notebook.

HAIM has separate training, validation and test groups. We use `haim09_group_map.csv` to match groups across the initial and expanded subsets, and check sample IDs and audio hashes for duplicates. Lyria Pro 3 is test-only.

We divide validation groups into three parts: training the combined decision rule (where needed), tuning thresholds, and selecting models. Development includes five Leave-One-Generator-Out (LOGO) folds and one extra fold that leaves out ACE-Step.


### External evaluation and data expansion

SunoCaps, AIME, Level4, and Echoes are used as external evaluation datasets.

HAIM subsets are used for additional training and robustness experiments, with separate group-aware partitions.

External evaluation data is kept separate from training and model selection.

## Folder layout

| Folder | Contents |
|---|---|
| `data/raw/` | Original datasets, downloaded archives, audio, and source metadata |
| `data/interim/` | Metadata tables, dataset splits, handcrafted features, embeddings, and manifests |

These directories are populated locally during data acquisition and preprocessing.

## Generated data artifacts

The following tables describe the main artifacts used throughout
the experiments. Prepared artifacts are distributed separately
through the project's Kaggle dataset.

### FakeMusicCaps

| File | Description |
|---|---|
| `audio_analysis.csv` | Audio metadata, captions, and technical audio statistics |
| `split_metadata.csv` | Full dataset metadata with train, validation, and test assignments |
| `pilot_metadata.csv` | Balanced pilot subset |
| `handcrafted_features_full.csv` | 36 handcrafted acoustic features per clip |
| `clap_embeddings_full.npz` | 512-dimensional CLAP embeddings |
| `mert_embeddings_full.npz` | 768-dimensional MERT embeddings |
| `muq_embeddings_full.npz` | 1,024-dimensional MuQ embeddings |

### MusicCaps and AI vs Real

| File | Description |
|---|---|
| `ai_vs_real_full.csv` | Metadata for the paired binary classification dataset |
| `musiccaps_handcrafted_features_full.csv` | Handcrafted features extracted from real audio |
| `musiccaps_clap_embeddings_full.npz` | CLAP embeddings for real audio |
| `musiccaps_mert_embeddings_full.npz` | MERT embeddings for real audio |
| `musiccaps_muq_embeddings_full.npz` | MuQ embeddings for real audio |

### External datasets and data expansion

| File | Description |
|---|---|
| `sunocaps_manifest.csv` | SunoCaps sample metadata |
| `aime_manifest.csv` | Original AIME evaluation subset |
| `aime_extra_manifest.csv` | Expanded AIME evaluation subset |
| `level4_manifest.csv` | Level4 evaluation metadata |
| `haim_manifest.csv` | Initial HAIM subset |
| `haim_extra_manifest.csv` | Expanded HAIM subset |
| `haim09_group_map.csv` | Group assignments for the expanded HAIM experiments |

External embedding files use the pattern `<dataset>_<representation>_embeddings.npz`, where the dataset stem is `sunocaps`, `aime`, `aime_extra`, `level4`, `haim` or `haim_extra`, and the representation is `clap`, `mert` or `muq` (for example, `haim_extra_muq_embeddings.npz`). The final 09b evaluation requires all three representations for the cohorts included in that run.

| Additional artifact | Purpose |
|---|---|
| `level4_extraction_versions.json` | Level 4 extraction environment metadata |
| `09_extraction_versions.json` | Expanded HAIM extraction environment metadata |

External NPZ files are matched to manifests by sample ID, not row order. The loader checks embedding dimensions, valid values, unique IDs, model names and audio hashes where available. For HAIM, it checks the hashes of the cropped audio, not the original full tracks. Keep each NPZ file with its matching manifest and extraction settings.

The saved 09b model and results are separate from the prepared data. Experiment 10b also needs the original Echoes results ZIP. Local caches can be reused to avoid repeating calculations.


## Personal data and ethical considerations

The datasets contain synthetic audio, publicly available music recordings, descriptive captions, and source identifiers.

Some recordings contain human or generated vocals. The project does not attempt to identify individual speakers, singers, or other people.

MusicCaps metadata contains YouTube video identifiers used for matching and retrieving the corresponding audio excerpts.

The project uses published research datasets and does not redistribute original music recordings.

## Known limitations and biases

- **Limited generator coverage.** The main training dataset contains only five generators. Additional datasets extend coverage but cannot represent all existing or future generation systems.
- **Prompt and genre bias.** The datasets reflect the musical descriptions, genres, and source selections used by their creators.
- **Technical shortcuts.** Differences in loudness, compression, recording quality, and frequency content may provide classification cues unrelated to intrinsic generator fingerprints.
- **Cross-dataset distribution shift.** High performance on FakeMusicCaps does not guarantee reliable performance on independently collected music.
- **External dataset labels.** Generator attribution relies on the labels provided by the original dataset creators.
- **Unknown generators.** Detecting previously unseen generators remains more challenging than classifying known generators.
- **Partial AI involvement.** The project primarily considers fully generated and human-made music rather than all possible human-AI production workflows.

## Ethical risks

Incorrect predictions may lead to false accusations regarding the origin of music.

The system is an experimental research tool and should not be treated as definitive evidence of AI involvement, authorship, or copyright infringement. Its predictions should not be used independently for copyright disputes, platform moderation, or decisions affecting musicians.

## References

- Comanducci, L., Bestagini, P., & Tubaro, S. (2024). [FakeMusicCaps: A Dataset for Detection and Attribution of Synthetic Music Generated via Text-to-Music Models](https://arxiv.org/abs/2409.10684).
- Agostinelli, A., et al. (2023). [MusicLM: Generating Music From Text](https://arxiv.org/abs/2301.11325).
- Civit, M., et al. (2024). [SunoCaps: A Novel Dataset of Text-Prompt Based AI-Generated Music with Emotion Annotations](https://doi.org/10.1016/j.dib.2024.110743).
- Solak, A., et al. (2025). [Benchmarking Music Generation Models and Metrics via Human Preference Studies](https://doi.org/10.1109/ICASSP49660.2025.10887745).
- [HAIM: Human-AI Music Datasets for AI Music Production Tracking Benchmark](https://arxiv.org/abs/2606.01686).
- [Echoes: A Semantically-Aligned Music Deepfake Detection Dataset](https://arxiv.org/abs/2603.23667).
