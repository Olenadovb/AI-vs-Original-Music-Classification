# Notebooks

This folder contains the main experiments of the AI vs Original Music Classification project. The notebooks are numbered in the order of the experiments.

## Notebook overview

| Notebooks | Description |
|---|---|
| 01–04 | Data exploration, feature extraction, baseline classification and error analysis |
| 05–07 | AI vs Real classification, unseen generator detection and open-set classification |
| 08a–08b | External datasets, feature fusion and model improvement |
| 09a–09b | Training data expansion and final model selection |
| 09c | Audio robustness and external evaluation |
| 10a | Audio compression and sampling-rate experiments |
| 10b | Open-set error analysis and model limitations |

## Running the notebooks

- Install the dependencies from `requirements.txt`.
- Download the prepared data as described in the [data card](../data/README.md).
- Follow the notebook order and check the required inputs before running each experiment.
- GPU access is recommended for embedding extraction. Most classification experiments can run locally on CPU.
- Audio robustness experiments require additional audio files.

Results, tables and figures are saved in the [`results/`](../results/) directory.

See the [main README](../README.md) for the project overview, methodology and final results.
