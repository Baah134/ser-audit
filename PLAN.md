# SER Audit: Beyond Accuracy

## Paper thesis

Current SOTA Speech Emotion Recognition models overfit to speaker identity rather than learning generalized emotional cues. We replicate 8 architectures, evaluate them under a strict speaker-independent protocol, and quantify the generalization gap.


## Target venue

IEEE conference (mid-tier). Clean replication audit with speaker-grouped cross-validation, proper metrics, and an SSL baseline.


## Model list (8 architectures)

| # | Model | Paper | Architecture type | Input features |
|---|-------|-------|-------------------|----------------|
| 1 | 1D-DCNN | Bhangale & Kothandaraman 2022 | Lightweight 1D-CNN | MFCC + LPCC + WPT + prosodic |
| 2 | Lightweight MS-CNN | Li et al. 2024 | Multi-scale CNN (A-Inception, AReLU, MCA-TCA) | MFCC as grayscale |
| 3 | CNN-LSTM | Kumar et al. 2023 | 1D-CNN → LSTM | Raw waveform |
| 4 | 2D-CNN-LSTM-Attention | Singh et al. 2023 | 2D-CNN → LSTM → Self-Attention | MFCC 2D matrices |
| 5 | Dual-Channel CNN-SSAE | Li et al. 2022 | Dual-branch CNN + Stacked Sparse Autoencoder | Mel + Inverse Mel spectrograms |
| 6 | EmoFormer | Hasan et al. 2024 | 2D-CNN → Transformer Encoder | MFCC |
| 7 | CNN-Transformer | Li 2025 | 4-block CNN → Multi-Head Self-Attention | MFCC |
| 8 | wav2vec2.0-base (NEW) | Jafarzadeh et al. 2024 / Baevski et al. 2020 | Frozen SSL encoder → Linear head | Raw waveform |

Model 8 is a frozen pretrained SSL feature extractor with a linear classifier. It tests the hypothesis that pretraining on thousands of speakers produces speaker-invariant representations. Minimal training cost.


## Datasets

| Dataset | Speakers | Gender split | Emotions | Clips (approx) | Language | Notes |
|---------|----------|-------------|----------|-----------------|----------|-------|
| EMO-DB | 10 | 5M / 5F | 7 | ~535 | German | Centerpiece dataset. All 8 models evaluated here. |
| RAVDESS | 24 | 12M / 12F | 8 | ~1440 | English | |
| SAVEE | 4 | 4M / 0F | 7 | ~480 | English | All male. SI folds = single-speaker test. Illustrative only. |
| TESS | 2 | 0M / 2F | 7 | ~2800 | English | All female. Cannot support generalization claims. Illustrative only. |
| EARS | 107 | mixed | 22 (subset used) | ~749 (EmoFormer subset) | English | Largest speaker pool. Used only for EmoFormer. |


## Evaluation protocol

### Control condition (replication fidelity check)
- Standard random 80/10/10 split, matching each paper's original protocol
- 3 random seeds per (model, dataset) pair
- Report: accuracy (to compare against paper), UAR, macro-F1
- Purpose: confirm replication accuracy matches original, audit over/under-performance

### Experimental condition (speaker-independent)
- Speaker-grouped k-fold cross-validation, k sized per dataset:

| Dataset | Fold scheme | Folds | Test speakers per fold | Seeds per fold |
|---------|------------|-------|----------------------|----------------|
| TESS | LOSO | 2 | 1 | 1 |
| SAVEE | LOSO | 4 | 1 | 1 |
| EMO-DB | LOSO | 10 | 1 | 3 |
| RAVDESS | Grouped | 6 | 4 | 1 |
| EARS | Grouped | 5 | ~21 | 1 |

- Report: mean +/- std of accuracy, UAR, macro-F1 across folds
- Report: chance level (1/num_classes) in every table
- EMO-DB is the centerpiece: all 8 models, 10-fold LOSO, 3 seeds = 30 runs/model

### Why seeds only on EMO-DB SI
- Folds already give speaker-level variance everywhere
- EMO-DB head-to-head comparison is where architecture rankings are made
- A 9-point gap between models could be seed noise on 535 clips
- 3 seeds x 10 folds = 30 runs/model, each ~minutes on EMO-DB. Feasible.
- Everywhere else, fold variance is the variance estimate. No extra seeds.


## Where seeds are used (summary)

| Context | Seeds | Why |
|---------|-------|-----|
| Control replication (all datasets) | 3 | Gives mean +/- std for fidelity check against papers |
| EMO-DB SI folds (head-to-head) | 3 per fold | Architecture ranking must be seed-robust |
| All other SI folds | 1 | Fold variance is sufficient; seeds would triple compute for no gain |


## Metrics

| Metric | Where used | Why |
|--------|-----------|-----|
| Accuracy | Control (fidelity check vs papers) | Papers only report accuracy |
| UAR (unweighted avg recall) | SI evaluation | SER community standard, handles class imbalance |
| Macro-F1 | SI evaluation | Complementary to UAR |
| Chance level | All SI tables | Contextualizes low scores (e.g., 18% vs chance 14%) |
| Confusion matrix | 1 per worst-collapse case | Shows whether model collapses to majority class |


## Compute budget estimate

### EMO-DB centerpiece (most expensive block)
- 8 models x 10 folds x 3 seeds = 240 runs
- Each run: ~5-15 min on P100 (535 clips, small models)
- Estimate: 20-60 GPU-hours
- Kaggle free tier: 30 GPU-hours/week → 1-2 weeks for this block

### All other datasets
- RAVDESS: 8 models x 6 folds x 1 seed = 48 runs
- SAVEE: 8 models x 4 folds x 1 seed = 32 runs
- TESS: 8 models x 2 folds x 1 seed = 16 runs
- EARS: 1 model (EmoFormer) x 5 folds x 1 seed = 5 runs
- Control splits: 8 models x ~4 datasets x 3 seeds = ~96 runs
- Estimate: 15-30 GPU-hours total

### Total: ~35-90 GPU-hours → 2-3 weeks of Kaggle free tier


## Stack

| Role | Tool | Why |
|------|------|-----|
| Training | Kaggle Notebooks (GPU T4x2 or P100) | Fast local SSD, free 30h/week GPU, no disconnects |
| Dev/debug | Google Colab (CPU/free GPU) | Interactive exploration |
| Code + configs + results | GitHub | Reproducibility, portfolio |
| Cold archive | Google Drive | Backup only, not training I/O |
| Feature cache | Kaggle Dataset (private, uploaded) | Precomputed features as .npy, reused across all runs |


## Repository structure

```
ser-audit/
  raw/                          # never edited, immutable
  manifest/
    manifest.csv                # THE source of truth
    verify_manifest.py          # validation script
  splits/
    emodb_loso_folds.json       # frozen fold assignments
    emodb_control_seeds.json    # random splits per seed
    ravdess_grouped_6fold.json
    savee_loso_folds.json
    tess_loso_folds.json
    ears_grouped_5fold.json
  features/                     # cached .npy arrays
    emodb_mfcc/
    emodb_mel/
    emodb_imel/
    emodb_raw/
    ...
  configs/
    1d_dcnn_emodb_si.yaml       # one config per experiment
    1d_dcnn_emodb_ctrl.yaml
    ...
  src/
    data/
      manifest.py               # manifest loader
      split.py                  # split generator (reads splits/*.json)
      features.py               # feature extraction + caching
      dataset.py                # PyTorch Dataset classes
    models/
      dcnn_1d.py
      ms_cnn.py
      cnn_lstm.py
      cnn_lstm_attention.py
      dual_channel.py
      emoformer.py
      cnn_transformer.py
      wav2vec2_linear.py
    train.py                    # config-driven, deterministic seeding
    evaluate.py                 # computes accuracy, UAR, macro-F1, confusion matrix
    utils.py
  results/
    runs.csv                    # one row per run, appended
  notebooks/
    01_inspect_data.ipynb       # manifest verification
    02_feature_sanity.ipynb     # spot-check features
    03_vertical_slice.ipynb     # first model end-to-end
    04_make_figures.ipynb       # regenerates all tables + figures from runs.csv
    05_kaggle_runner.ipynb      # the main Kaggle training notebook
  figures/                      # black and white, publication-ready
  README.md
  requirements.txt
```


## runs.csv schema

Every training run appends exactly one row. Final tables are generated by grouping this file.

```
model, dataset, split_type, fold_id, seed, epoch,
accuracy, uar, macro_f1, chance_level,
num_train_speakers, num_test_speakers, num_train_clips, num_test_clips,
gpu, wall_time_sec, timestamp
```


## manifest.csv schema

Every audio file in the study has exactly one row. All splits, features, and runs are driven from this file. If speaker_id is wrong here, the entire paper is invalid.

```
filepath, dataset, speaker_id, gender, emotion, duration_sec, sample_rate, num_samples
```

### Speaker ID sources (verify against these)
- RAVDESS: actor number encoded in filename (01-24)
- EMO-DB: speaker code prefix in filename (03, 08, 09, 10, 11, 12, 13, 14, 15, 16)
- SAVEE: speaker prefix (DC, JE, JK, KL)
- TESS: speaker prefix (OAF = older female, YAF = younger female)
- EARS: speaker directory name (p001-p107)


## Phased execution plan

### Phase 0 | Setup (Day 1)
- [x] Decide stack: Kaggle primary, GitHub for code, Drive for backup
- [ ] Create GitHub repo with skeleton above
- [ ] Create Kaggle account, phone-verify, enable GPU + internet
- [ ] Attach public Kaggle datasets: RAVDESS, EMO-DB, SAVEE, TESS
- [ ] Upload EARS EmoFormer subset as private Kaggle dataset
- [ ] Run `!ls /kaggle/input/` to confirm all data accessible

### Phase 1 | Manifest (Days 2-3)
- [ ] Write manifest builder script per dataset
- [ ] Parse speaker IDs from filenames/directories
- [ ] Cross-check speaker IDs against dataset documentation
- [ ] Verify: unique speaker count matches expected (10, 24, 4, 2, 107)
- [ ] Verify: emotion labels match dataset specs
- [ ] Verify: no duplicate filepaths
- [ ] Generate manifest.csv, commit to repo
- [ ] Peer-review the manifest (have supervisor spot-check)

### Phase 2 | Freeze splits (Day 4)
- [ ] Write split generator that reads manifest.csv
- [ ] Generate LOSO folds for EMO-DB (10), SAVEE (4), TESS (2)
- [ ] Generate grouped 6-fold for RAVDESS
- [ ] Generate grouped 5-fold for EARS
- [ ] Generate control random splits (3 seeds each)
- [ ] Verify: no speaker overlap between train/test in any SI fold
- [ ] Save all splits as JSON to splits/, commit
- [ ] Write and run overlap-check unit test

### Phase 3 | Feature cache (Days 5-6)
- [ ] Implement feature extractors: MFCC, Mel spectrogram, IMel spectrogram, raw waveform, aggregated hand-crafted (LPCC + WPT + prosodic)
- [ ] Extract and cache features per (dataset, feature_type) as .npy
- [ ] Upload cached features as private Kaggle dataset for fast attachment
- [ ] Spot-check: visualize one MFCC, one Mel, one IMel to confirm correctness

### Phase 4 | Harness + vertical slice (Days 7-9)
- [ ] Implement config-driven train.py with deterministic seeding
- [ ] Implement evaluate.py (accuracy, UAR, macro-F1, confusion matrix)
- [ ] Implement Model 1: 1D-DCNN
- [ ] Run 1D-DCNN on EMO-DB control split, 3 seeds
- [ ] Compare replicated accuracy to paper (target: 93-94% on EMO-DB)
- [ ] If match: spine validated, proceed
- [ ] If mismatch: debug before scaling (do NOT implement model 2)

### Phase 5 | Scale to 8 models (Days 10-20)
Order: validate each model's control accuracy BEFORE running SI folds.

- [ ] Model 2: Lightweight MS-CNN → control check → SI folds
- [ ] Model 3: CNN-LSTM → control check → SI folds
- [ ] Model 4: 2D-CNN-LSTM-Attention → control check → SI folds
- [ ] Model 5: Dual-Channel CNN-SSAE → control check → SI folds
- [ ] Model 6: EmoFormer → control check → SI folds
- [ ] Model 7: CNN-Transformer → control check → SI folds
- [ ] Model 8: wav2vec2.0-base (frozen + linear) → control check → SI folds

### Phase 6 | Aggregate + figures (Days 21-22)
- [ ] Generate all tables from runs.csv (groupby model/dataset/split_type)
- [ ] Table 1: Dataset properties (speakers, clips, emotions, fold scheme)
- [ ] Table 2: Control replication accuracy vs. reported (fidelity check)
- [ ] Table 3: SI evaluation, all 8 models on EMO-DB (mean +/- std, UAR, F1, chance)
- [ ] Table 4: SI evaluation, per-dataset results for models tested on multiple datasets
- [ ] Figure 1: Bar chart, replicated vs SI accuracy (black and white)
- [ ] Figure 2: Confusion matrix for worst-collapse case
- [ ] Figure 3 (if data supports): SI gap vs. number of training speakers

### Phase 7 | Write + document (Days 23-26)
- [ ] Reframe narrative: systematic audit, not discovery
- [ ] Fix all manuscript errors (template placeholder, citation inconsistencies, author name, typos)
- [ ] Add dataset table with speaker counts and fold schemes
- [ ] Report metrics properly (UAR + F1 alongside accuracy, chance baselines)
- [ ] Explain control over-performance (augmentation audit, not under-fitting argument)
- [ ] Position TESS/SAVEE as structural indictment, not generalization evidence
- [ ] Acknowledge EMO-DB/EmoFormer-EARS confound, present within-dataset comparison
- [ ] Write README with reproduction instructions
- [ ] Final supervisor review


## Key risks and mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| Wrong speaker IDs in manifest | Entire paper invalid | Phase 1 verification + unit tests + supervisor spot-check |
| Kaggle GPU quota exhausted | Training stalls | Monitor hours, prioritize EMO-DB centerpiece first |
| Control accuracy does not replicate | Cannot claim SI gap | Debug in Phase 4 before scaling. Do not proceed until fidelity confirmed. |
| wav2vec2.0 does not fit on P100 | Missing SSL baseline | Use wav2vec2.0-base (95M params), freeze encoder, only train linear head |
| EARS subset upload issues | EmoFormer not testable | Subset is ~749 files, small. Upload as private dataset. |


## Decisions locked

- Target: IEEE conference
- Mitigation baselines: deferred to a separate paper
- Narrative: systematic audit, not discovery
- Centerpiece: EMO-DB, all 8 models, LOSO, 3 seeds
- TESS/SAVEE: illustrative, excluded from headline rankings
- Seeds: 3 for control replication, 3 per fold on EMO-DB SI only, 1 everywhere else
- Figures: black and white
- SSL model: wav2vec2.0-base, frozen encoder + linear head
