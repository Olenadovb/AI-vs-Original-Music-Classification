# Models

This directory contains trained model artifacts produced during the AI Music Origin Classification experiments.

Model artifacts are stored separately and are not committed to Git to keep the repository lightweight.

## Final selected model

The final classification pipeline is produced by `09b-robustness-and-generalization.ipynb`.

It combines CLAP, MERT, and MuQ embeddings for binary AI detection, known-generator attribution, and open-set recognition.

The frozen pipeline is used in subsequent audio robustness, codec robustness, and open-set error analysis experiments.

## Download

The final model is available on Hugging Face:

**[AI Music Origin Classifier](https://huggingface.co/olenkadovb/ai-music-origin-classifier)**

From the project root, install the required dependencies:

```bash
pip install -r requirements.txt
```

Download the trained classification pipeline:

```bash
python scripts/download_model.py
```

The following files are restored automatically:

```text
models/
└── robustness09/
    ├── selected_pipeline09.joblib
    └── selected_pipeline09_environment.json
```

No retraining is required.

## Model loading

```python
import joblib

bundle = joblib.load(
    "models/robustness09/selected_pipeline09.joblib"
)
```

The loaded bundle contains trained classifiers, preprocessing components, model configuration, and calibrated decision thresholds.

The pipeline requires compatible audio embeddings and the corresponding inference procedure.

Use the software versions specified in the accompanying environment file. Only load Joblib artifacts from trusted sources.

## Intermediate experimental models

Earlier notebooks may generate additional model artifacts:

| Artifact | Experiment |
|---|---|
| `final_pipeline/muq_hierarchical.joblib` | Hierarchical classification |
| `robust_pipeline/selected_pipeline.joblib` | Parallel fusion and training-data expansion |
| `robustness09/selected_pipeline09.joblib` | Final selected pipeline |

Only the final selected pipeline is required for the final model demonstration and subsequent robustness experiments.

Pretrained CLAP, MERT, and MuQ encoder weights are obtained from their original repositories.

See the [Data Card](../data/README.md) for dataset sources and precomputed feature artifacts.