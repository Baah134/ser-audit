"""
generate_splits.py — Phase 2 of the SER audit pipeline.

Reads manifest.csv and generates frozen train/test split assignments
for both control (random) and speaker-independent (SI) conditions.

Outputs JSON files to splits/ directory. These are generated ONCE and
committed to the repo. Every training run reads from these files to
guarantee identical splits across all models, seeds, and reruns.

Split schemes (from PLAN.md):
  - TESS   (2 speakers):  LOSO, 2 folds
  - SAVEE  (4 speakers):  LOSO, 4 folds
  - EMO-DB (10 speakers): LOSO, 10 folds
  - RAVDESS (24 speakers): Grouped 6-fold (4 speakers per test fold)
  - EARS   (107 speakers): Grouped 5-fold (~21 speakers per test fold)
    (EARS added separately when data is available)

Control condition:
  - Random 80/10/10 split, 3 seeds (0, 1, 2)
  - Speaker leakage is EXPECTED here (that's the point)
"""

import json
import csv
import os
import random
from collections import defaultdict
from pathlib import Path


MANIFEST_PATH = "manifest.csv"
SPLITS_DIR = "splits"

# Number of control seeds
CONTROL_SEEDS = [0, 1, 2]

# SI fold schemes per dataset
SI_SCHEMES = {
    "tess":    {"type": "loso"},          # 2 folds
    "savee":   {"type": "loso"},          # 4 folds
    "emodb":   {"type": "loso"},          # 10 folds
    "ravdess": {"type": "grouped", "k": 6},  # 4 speakers/fold
}


def load_manifest(path):
    with open(path, "r") as f:
        return list(csv.DictReader(f))


def get_dataset_rows(manifest, dataset):
    return [r for r in manifest if r["dataset"] == dataset]


def get_speakers(rows):
    return sorted(set(r["speaker_id"] for r in rows))


# ──────────────────────────────────────────────────────────────────────
# Control splits (random 80/10/10)
# ──────────────────────────────────────────────────────────────────────
def generate_control_split(rows, seed):
    """Random 80/10/10 split. Speaker leakage is intentional."""
    rng = random.Random(seed)
    indices = list(range(len(rows)))
    rng.shuffle(indices)

    n = len(indices)
    train_end = int(0.8 * n)
    val_end = int(0.9 * n)

    filepaths = [r["filepath"] for r in rows]
    return {
        "train": [filepaths[i] for i in indices[:train_end]],
        "val":   [filepaths[i] for i in indices[train_end:val_end]],
        "test":  [filepaths[i] for i in indices[val_end:]],
    }


# ──────────────────────────────────────────────────────────────────────
# Speaker-independent splits
# ──────────────────────────────────────────────────────────────────────
def generate_loso_folds(rows, speakers):
    """Leave-One-Speaker-Out: one fold per speaker."""
    folds = []
    speaker_to_files = defaultdict(list)
    for r in rows:
        speaker_to_files[r["speaker_id"]].append(r["filepath"])

    for i, test_speaker in enumerate(speakers):
        train_speakers = [s for s in speakers if s != test_speaker]
        fold = {
            "fold": i,
            "test_speakers":  [test_speaker],
            "train_speakers": train_speakers,
            "test":  speaker_to_files[test_speaker],
            "train": [],
        }
        for s in train_speakers:
            fold["train"].extend(speaker_to_files[s])
        folds.append(fold)
    return folds


def generate_grouped_folds(rows, speakers, k, seed=42):
    """Group speakers into k folds. Deterministic shuffle with fixed seed."""
    rng = random.Random(seed)
    shuffled = list(speakers)
    rng.shuffle(shuffled)

    # Distribute speakers across k groups as evenly as possible
    groups = [[] for _ in range(k)]
    for i, speaker in enumerate(shuffled):
        groups[i % k].append(speaker)

    speaker_to_files = defaultdict(list)
    for r in rows:
        speaker_to_files[r["speaker_id"]].append(r["filepath"])

    folds = []
    for i in range(k):
        test_speakers = groups[i]
        train_speakers = [s for g_idx, g in enumerate(groups) if g_idx != i for s in g]
        fold = {
            "fold": i,
            "test_speakers":  sorted(test_speakers),
            "train_speakers": sorted(train_speakers),
            "test":  [],
            "train": [],
        }
        for s in test_speakers:
            fold["test"].extend(speaker_to_files[s])
        for s in train_speakers:
            fold["train"].extend(speaker_to_files[s])
        folds.append(fold)
    return folds


# ──────────────────────────────────────────────────────────────────────
# Verification
# ──────────────────────────────────────────────────────────────────────
def verify_si_folds(folds, dataset_name):
    """Check that no speaker appears in both train and test for any fold."""
    print(f"\n  Verifying {dataset_name} SI folds...")
    all_ok = True
    for fold in folds:
        test_set = set(fold["test_speakers"])
        train_set = set(fold["train_speakers"])
        overlap = test_set & train_set
        if overlap:
            print(f"    [FAIL] Fold {fold['fold']}: speaker overlap {overlap}")
            all_ok = False

        # Check file counts
        test_files = set(fold["test"])
        train_files = set(fold["train"])
        file_overlap = test_files & train_files
        if file_overlap:
            print(f"    [FAIL] Fold {fold['fold']}: {len(file_overlap)} files in both train and test")
            all_ok = False

    if all_ok:
        n_folds = len(folds)
        total_test = sum(len(f["test"]) for f in folds)
        total_train = sum(len(f["train"]) for f in folds)
        print(f"    [PASS] {n_folds} folds, no speaker or file overlap")
        for f in folds:
            print(f"      Fold {f['fold']}: train={len(f['train'])} clips "
                  f"({len(f['train_speakers'])} spk), "
                  f"test={len(f['test'])} clips "
                  f"({len(f['test_speakers'])} spk: {f['test_speakers']})")
    return all_ok


def verify_control_split(split, seed, dataset_name, total_rows):
    """Basic sanity checks on control split."""
    n_train = len(split["train"])
    n_val = len(split["val"])
    n_test = len(split["test"])
    total = n_train + n_val + n_test
    all_files = set(split["train"]) | set(split["val"]) | set(split["test"])

    ok = True
    if total != total_rows:
        print(f"    [FAIL] {dataset_name} seed={seed}: {total} files vs {total_rows} expected")
        ok = False
    if len(all_files) != total:
        print(f"    [FAIL] {dataset_name} seed={seed}: {total - len(all_files)} duplicate files")
        ok = False
    if ok:
        print(f"    [PASS] seed={seed}: train={n_train}, val={n_val}, test={n_test}")
    return ok


# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────
def main():
    os.makedirs(SPLITS_DIR, exist_ok=True)
    manifest = load_manifest(MANIFEST_PATH)
    print(f"Loaded manifest: {len(manifest)} rows")

    for dataset_name, scheme in SI_SCHEMES.items():
        rows = get_dataset_rows(manifest, dataset_name)
        speakers = get_speakers(rows)
        print(f"\n{'='*60}")
        print(f"{dataset_name.upper()}: {len(rows)} clips, {len(speakers)} speakers")
        print(f"{'='*60}")

        # ── Control splits ──
        print(f"\n  Control splits (random 80/10/10):")
        control_data = {}
        for seed in CONTROL_SEEDS:
            split = generate_control_split(rows, seed)
            control_data[f"seed_{seed}"] = split
            verify_control_split(split, seed, dataset_name, len(rows))

        ctrl_path = os.path.join(SPLITS_DIR, f"{dataset_name}_control.json")
        with open(ctrl_path, "w") as f:
            json.dump(control_data, f, indent=2)
        print(f"  Saved → {ctrl_path}")

        # ── SI splits ──
        if scheme["type"] == "loso":
            folds = generate_loso_folds(rows, speakers)
        elif scheme["type"] == "grouped":
            folds = generate_grouped_folds(rows, speakers, scheme["k"])

        verify_si_folds(folds, dataset_name)

        si_path = os.path.join(SPLITS_DIR, f"{dataset_name}_si_folds.json")
        with open(si_path, "w") as f:
            json.dump(folds, f, indent=2)
        print(f"  Saved → {si_path}")

    print(f"\n{'='*60}")
    print("All splits generated and verified.")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
