# AI vs Original Music Classification

![license](https://img.shields.io/badge/license-MIT-blue.svg)

Semester project for the Artificial Intelligence course at the Ukrainian Catholic University (2026).

This project studies whether audio features and pretrained embeddings can distinguish AI-generated music from human-made music and identify its generator. Our hypothesis is that music generation models leave characteristic traces that classifiers can learn to recognize.
We study three related tasks:

- **AI vs Real detection:** distinguish AI-generated music from human-made music.
- **Generator attribution:** identify which of five known generators produced a clip.
- **Open-set classification:** detect AI-generated music from generators outside the known classes.

Our best closed-set model achieves **98.96% test Macro F1** on FakeMusicCaps. The final open-set pipeline achieves **99.32% binary accuracy** and **91.91% end-to-end accuracy** on the original test cohort. However, performance drops on several unseen generators and under audio compression. High closed-set accuracy does not guarantee reliable generalization.


## Data

| Dataset | Use in the project |
|---|---|
| [FakeMusicCaps](https://zenodo.org/records/15063698) | Acoustic analysis and classification of five known generators |
| [MusicCaps](https://huggingface.co/datasets/google/MusicCaps) | Captions and real music for AI vs Real detection |
| [HAIM](https://huggingface.co/datasets/mippia/HAIM) | Binary training expansion, held-out evaluation and robustness tests |
| [SunoCaps](https://www.kaggle.com/datasets/miguelcivit/sunocaps) | External evaluation on Suno |
| [AIME](https://huggingface.co/datasets/disco-eth/AIME) | External evaluation across additional generators and real music |
| Level 4 | External evaluation on ACE-Step 1.5, SA3 Medium and YuE 2 |
| [Echoes](https://huggingface.co/datasets/Octavian97/Echoes) | Final external evaluation across 12 generator families |

FakeMusicCaps contains 27,605 clips from five generators, based on 5,521 MusicCaps entries. We use 10-second clips and a group-aware 70/15/15 split so that versions of the same prompt do not appear in different splits. Later experiments also check for overlap with external datasets.

Raw audio is not stored in this repository. See the [data card](data/README.md) for data sources, licenses, preprocessing, splits and file descriptions.

**Prepared data:** [AI Music Origin Precomputed Embeddings on Kaggle](https://www.kaggle.com/datasets/olenadovbenchuk/ai-music-origin-precomputed-embeddings).


## Method

We compare four audio representations:

| Representation | Dimensions | Description |
|---|---:|---|
| Handcrafted | 36 | Energy, spectral features and MFCCs, extracted with librosa |
| [CLAP](https://huggingface.co/laion/clap-htsat-unfused) | 512 | Pretrained audio-text embeddings |
| [MERT](https://huggingface.co/m-a-p/MERT-v1-95M) | 768 | Pretrained music embeddings |
| [MuQ](https://github.com/tencent-ailab/MuQ) | 1,024 | Pretrained music embeddings |

All pretrained encoders are frozen. In the initial closed-set experiments, we train Logistic Regression, SVM and k-NN classifiers for each representation. The five best combinations are selected by validation Macro F1 and evaluated on the test set.

### From closed-set to open-set classification

A closed-set classifier must assign every clip to a known class, even if its source was never seen during training. To address this, we introduce a binary AI vs Real decision followed by generator attribution and novelty detection.

We use Leave-One-Generator-Out (LOGO) experiments to study how the model handles unknown generators. We also combine embeddings, test parallel classification scores and add HAIM examples to improve binary detection on newer generators.

## Final pipeline

The final model uses a two-stage classification pipeline:

1. **Feature extraction:** CLAP, MERT and MuQ embeddings are extracted from a 10-second audio clip, standardized and combined into a balanced 2,304-dimensional feature vector.
2. **AI vs Real classification:** The AI scores from two Logistic Regression classifiers are combined: the fused binary classifier (75%) and the MuQ multiclass classifier (25%).
3. **Generator attribution:** If the clip is classified as AI-generated, a Logistic Regression classifier uses the fused embeddings to predict the generator.
4. **Unknown generator detection:** Maximum Softmax Probability (MSP) is used to reject predictions with insufficient confidence.

The binary classifier uses 2,792 additional HAIM training samples. The final configuration and decision thresholds are selected using development data.

The pipeline produces one of three types of predictions:

- **Real Music**
- **Known AI** — one of the five known generators
- **Unknown AI** — AI-generated music that cannot be confidently assigned to a known generator.

## Results

### 1. Closed-set generator classification

The following table summarizes the initial five-generator classification experiment. The five best combinations by validation Macro F1 were evaluated on the test set.

| Representation + classifier | Validation Macro F1 | Test Macro F1 |
|---|---:|---:|
| MuQ + SVM | 0.986 | **0.990** |
| MuQ + Logistic Regression | 0.980 | 0.984 |
| MERT + SVM | 0.968 | 0.953 |
| MERT + Logistic Regression | 0.963 | 0.956 |
| CLAP + SVM | 0.923 | 0.917 |
| Handcrafted + SVM | 0.859 | – |
| Majority-class baseline | 0.067 | – |

Music-focused embeddings (MuQ and MERT) performed best. The best closed-set model, MuQ + SVM, misclassified 43 of 4,145 test clips. MFCCs were the strongest handcrafted feature group in our analysis.

![Closed-set confusion matrices](results/figures/top5_confusion_matrices_full.png)

### 2. Final performance on the original test cohort

The final pipeline is evaluated on 4,855 original test clips: 4,075 AI-generated clips and 780 real clips, after overlap filtering. This is a different task and cohort from the closed-set experiment above.

| Metric | Final pipeline (09b) |
|---|---:|
| Binary accuracy | **99.32%** |
| AI recall | 99.88% |
| Real false positive rate | 3.59% |
| End-to-end accuracy | **91.91%** |
| Correct known-generator recall | 91.04% |

![Final pipeline confusion matrix](results/robustness09/known_confusion.png)

The model rarely confuses known generators with one another. Most attribution errors come from rejecting known-generator clips as Unknown AI. This is a trade-off between retaining known-class predictions and detecting unknown sources.

### 3. Improvement in unknown generator detection

The table shows reported end-to-end Unknown Recall across model iterations: the percentage of AI clips from outside the attribution classes that are correctly returned as Unknown AI.

| Evaluation source | Initial (08) | Improved (08b) | Final (09b) |
|---|---:|---:|---:|
| SunoCaps | 0.39% | 33.59% | **40.63%** |
| ACE-Step 1.5 | 18.03% | 47.54% | **81.97%** |
| YuE 2 | 0.00% | 34.43% | **52.46%** |
| SA3 Medium | 6.56% | 24.59% | **29.51%** |

These are retrospective comparisons across iterations. See `results/robustness09/actual08_paired_comparison.csv` for the matched 08b vs 09b comparison. ACE-Step is not fully unseen to the final binary classifier because HAIM includes ACE-Step training examples.

The final model improves unknown detection on these sources, but this does not mean that every unseen generator is reliably detected. There is also a cost on the original test cohort: end-to-end accuracy decreases from 94.79% (08b) to 91.91% (09b) in the reported comparison.

### 4. External generalization on Echoes

We evaluate the frozen final model on 1,200 AI-generated clips from 12 generator families (100 clips per family). Eight families are treated as unseen under our evaluation protocol; the remaining four are familiar, related or have uncertain attribution status.

| Metric | Result |
|---|---:|
| AI recall across all 12 families | 58.25% (699/1,200) |
| AI recall across eight unseen families | 44.50% (356/800) |
| End-to-end Unknown Recall across eight unseen families | 24.63% (197/800) |

This evaluation subset contains only AI-generated clips, so it cannot measure real false positives or overall binary accuracy.

![Failure stages on Echoes](results/open_set10/echoes_failure_stages.png)

The failure analysis shows three different outcomes:

| Generator | Main finding |
|---|---|
| DiffRhythm | 59% correctly returned as Unknown AI |
| SongGen | 100% incorrectly attributed to Mustango, despite being detected as AI |
| Udio | 95% incorrectly returned as Real |

The binary decision and novelty rejection can fail for different reasons. The additional analysis in notebook 10b shows that SongGen receives highly confident known-class predictions, while many Udio clips fail at the binary decision. Changing thresholds alone does not solve all of these problems.

### 5. Audio robustness

We test the frozen pipeline on 190 HAIM tracks and 1,301 audio variants, including loudness normalization, silence, MP3 compression and different 10-second segments (09c). We then run a controlled codec experiment on 80 tracks and 480 variants (10a), with 20 tracks per source.

| Audio condition | Jamendo real recall | ACE-Step AI recall | MusicGen AI recall | Lyria AI recall |
|---|---:|---:|---:|---:|
| Clean | 100% | 95% | 100% | 15% |
| PCM 16 kHz control | 100% | 95% | 100% | 15% |
| MP3 16 kHz, 64 kbps | 50% | 100% | 100% | 85% |
| MP3 16 kHz, 128 kbps | 55% | 100% | 100% | 90% |
| Native-rate direct | 100% | 30% | 100% | 10% |
| Native-rate MP3, 128 kbps | 100% | 30% | 90% | 10% |

These results show that audio encoding and preprocessing can affect model predictions. The transformed audio is used only for evaluation, and the final model is not retrained on it.

## Reproducing the results

### 1. Install dependencies

```bash
pip install -r requirements.txt
pip install -e .
```
Raw audio and embedding extraction notebooks may require additional audio libraries, pretrained encoder dependencies, GPU access and dataset credentials. See the relevant notebook setup cells.

### 2. Download the prepared data (recommended)
```bash
python scripts/download_prepared_data.py
```

This restores prepared metadata, splits, features and embeddings into `data/interim/` from the [Kaggle dataset](https://www.kaggle.com/datasets/olenadovbenchuk/ai-music-origin-precomputed-embeddings). It avoids repeating expensive feature extraction for most classification experiments.

For full reproduction from raw audio, start with `python scripts/download_data.py` and follow the [data card](data/README.md) to retrieve the remaining datasets, prepare splits and extract embeddings. Raw-audio robustness tests and some external evaluations need additional audio or saved evaluation artifacts.

### 3. Run the experiment notebooks

Notebooks are organized by experiment stage. When using prepared data, skip extraction steps for artifacts already available. Run the classification and evaluation notebooks after their required inputs are available.

| Stage | Purpose |
|---|---|
| 01–04 | EDA, handcrafted features, embeddings, baseline classification and error analysis |
| 05–06a | AI vs Real, unseen-generator experiments and external Suno study |
| 07 | Feature fusion, representation comparison, cross-dataset and newer-generator generalization, and content-based error analysis |
| 08–08b | Hierarchical open-set classification, external embeddings, feature fusion, parallel classification and data expansion |
| 09a | Expanded HAIM embeddings |
| 09b | Final model selection, controlled ablations and evaluation |
| 09c | Frozen-model audio robustness and external evaluation on Echoes |
| 10a | Controlled codec and sampling-rate experiment |
| 10b | Open-set failure analysis and threshold diagnostics |

For the initial experiments, a smaller pilot dataset of 3,000 clips can be selected using `DATASET_MODE = "pilot"` where supported. The final pipeline and reported final results use the full prepared data.

Notebook 09b can run locally on CPU with the required precomputed embeddings. It saves the selected sklearn pipeline as `selected_pipeline09.joblib`, along with environment information. The robustness notebooks use the saved model rather than fitting a new one. The prepared data package is separate from the saved model and the outputs of earlier evaluation notebooks.

## Repository structure

| Path | Contents |
|---|---|
| [`data/`](data/) | Data card and local data folders |
| [`notebooks/`](notebooks/) | Experiments in numbered stages |
| [`scripts/`](scripts/) | Data download and preparation scripts |
| [`results/`](results/) | Evaluation metrics, plots and experiment outputs |
| `requirements.txt` | Project dependencies |
| `LICENSE` | MIT license for the project code |


## Limitations and future work

- The model struggles with some unseen generators. More diverse training data is needed.
- Audio compression and preprocessing affect predictions. Future work could improve audio robustness.
- Unknown generators are sometimes classified as known ones. Better novelty detection methods could reduce these errors.
- The attribution classifier covers only five generators.
- Further clustering analysis could help explain differences between generators.

## Team

| Member | Responsibilities | Contribution |
|---|---|---:|
| Alina Bodnar ([@alinabodnarpn](https://github.com/alinabodnarpn)) | Handcrafted acoustic feature extraction, exploratory data analysis (EDA), feature group comparison, feature importance analysis, and AI vs Real classification | 33.33 % |
| Sofia Vitchynkina ([@vitchynkinas](https://github.com/vitchynkinas)) | Baseline classification and evaluation using Logistic Regression, SVM, and k-NN across four audio representations; feature fusion, quantitative representation comparison, cross-dataset, unseen- and newer-generator generalization, content-based error analysis | 33.33 % |
| Olena Dovbenchuk ([@Olenadovb](https://github.com/Olenadovb)) | Dataset preparation, group-aware data splitting, CLAP, MERT and MuQ embeddings, PCA/UMAP visualization, and cross-model error analysis, open-set classification, feature fusion, data expansion, final pipeline development, external evaluation| 33.33 % |

Mentor: Olesia Omelchuk

## AI usage

| Tool | Used for | How the results were checked |
|---|---|---|
| ChatGPT | Project planning, experiment design, coding assistance, debugging, result analysis and documentation | Code was reviewed and tested, and results were checked against notebook outputs. |
| Claude | Drafting and improving project documentation | The team reviewed the text and checked the information against the project files and results. |

## License

The code in this repository is released under the MIT license (see [LICENSE](LICENSE)).

Third-party datasets remain subject to their original licenses and terms of use. The MIT license does not cover the original data or necessarily apply to derived artifacts such as embeddings and trained models.

See the [data card](data/README.md) for dataset sources, licenses and references.

This project is intended for research and educational purposes.

The repository is based on the course template [`ucu-ai-course/project-template`](https://github.com/ucu-ai-course/project-template).
![license](https://img.shields.io/badge/license-MIT-blue.svg)
