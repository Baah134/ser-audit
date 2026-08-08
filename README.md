# Beyond Accuracy: What Are Speech Emotion Recognition Models Learning?

A systematic, speaker-independent evaluation of 8 SER architectures across 5 benchmark datasets (EMO-DB, RAVDESS, SAVEE, TESS, EARS). This study quantifies the generalization gap between standard random-split evaluation and strict speaker-disjoint protocols, exposing the degree to which current models memorize speaker identity rather than learning emotional cues.


## Key finding

Models reporting 90-100% accuracy on standard splits collapse to 30-50% under speaker-independent evaluation. Pure convolutional architectures are most affected; transformer-based and self-supervised models retain more generalization, though all architectures degrade significantly.


## Models evaluated

| Model | Type | Source |
|-------|------|--------|
| 1D-DCNN | Lightweight CNN | Bhangale & Kothandaraman 2022 |
| Lightweight MS-CNN | Multi-scale CNN | Li et al. 2024 |
| CNN-LSTM | Hybrid CNN-RNN | Kumar et al. 2023 |
| 2D-CNN-LSTM-Attention | Hybrid + Self-Attention | Singh et al. 2023 |
| Dual-Channel CNN-SSAE | Dual-branch fusion | Li et al. 2022 |
| EmoFormer | CNN-Transformer | Hasan et al. 2024 |
| CNN-Transformer | CNN + Multi-Head Attention | Li 2025 |
| wav2vec2.0 + Linear | Frozen SSL + classifier | Baevski et al. 2020 |


## Evaluation protocol

Every model is evaluated under two conditions on the same data:

**Control (replication check):** standard random 80/10/10 split matching the original papers. Accuracy reported for fidelity comparison.

**Speaker-independent:** speaker-grouped k-fold cross-validation where no speaker appears in both train and test. Fold scheme sized per dataset (LOSO for small corpora, grouped k-fold for large). Metrics: accuracy, UAR, macro-F1, with chance-level baselines.

EMO-DB (10 speakers, LOSO, 3 seeds per fold) serves as the controlled head-to-head comparison across all 8 architectures.


## Datasets

| Dataset | Speakers | Emotions | Fold scheme |
|---------|----------|----------|-------------|
| EMO-DB | 10 | 7 | LOSO (10 folds) |
| RAVDESS | 24 | 8 | Grouped 6-fold |
| SAVEE | 4 | 7 | LOSO (4 folds) |
| TESS | 2 | 7 | LOSO (2 folds) |
| EARS | 107 | 22 | Grouped 5-fold |


## Repository structure

```
ser-audit/
  raw/                  # original datasets (not tracked, see setup)
  manifest/
    manifest.csv        # one row per audio file: path, speaker, emotion, etc.
  splits/
    *.json              # frozen fold assignments, generated once
  features/             # cached feature arrays (not tracked)
  configs/
    *.yaml              # one config per experiment
  src/
    data/               # manifest loader, split generator, feature extraction, datasets
    models/             # one file per architecture
    train.py            # config-driven training with deterministic seeding
    evaluate.py         # accuracy, UAR, macro-F1, confusion matrices
  results/
    runs.csv            # one row per completed run
  notebooks/
    01_inspect_data.ipynb
    02_feature_sanity.ipynb
    03_vertical_slice.ipynb
    04_make_figures.ipynb
    05_kaggle_runner.ipynb
  figures/              # black-and-white publication figures
```


## Setup

### Requirements

```
Python 3.10+
torch >= 2.0
torchaudio
transformers (for wav2vec2.0)
librosa
scikit-learn
numpy
pandas
pyyaml
matplotlib
```

### Data

Datasets are not included in this repo. To reproduce:

1. Attach the following public Kaggle datasets to your notebook:
   - RAVDESS: search "ravdess" on Kaggle Datasets
   - EMO-DB: search "berlin emodb" on Kaggle Datasets
   - SAVEE: search "savee" on Kaggle Datasets
   - TESS: search "tess" on Kaggle Datasets
2. For EARS, upload the EmoFormer 749-file subset as a private Kaggle dataset.
3. Run `manifest/build_manifest.py` to generate `manifest.csv` from the attached data paths.
4. Run `splits/generate_splits.py` to freeze all fold assignments.

### Reproduce all results

```bash
# 1. Generate features (once)
python src/data/features.py --manifest manifest/manifest.csv --output features/

# 2. Run all experiments
python src/train.py --config configs/<model>_<dataset>_<split>.yaml

# 3. Generate tables and figures
jupyter notebook notebooks/04_make_figures.ipynb
```

All runs append to `results/runs.csv`. Tables and figures are regenerated from that single file.


## Reproduce every table

| Paper table | Command |
|-------------|---------|
| Table 1: Dataset properties | Static, in manuscript |
| Table 2: Replication fidelity | `groupby(model, dataset).filter(split_type=='control')` on runs.csv |
| Table 3: EMO-DB head-to-head | `groupby(model, seed).filter(dataset=='emodb', split_type=='si')` on runs.csv |
| Table 4: Cross-dataset SI | `groupby(model, dataset).filter(split_type=='si')` on runs.csv |


## Citation

```
@inproceedings{baahmensah2026beyond,
  title={Beyond Accuracy: What Are Speech Emotion Recognition Models Learning?},
  author={Baah-Mensah, Prince and Owusu Asamoah, Dennis},
  booktitle={Proceedings of [IEEE Conference]},
  year={2026}
}
```


## License

MIT
