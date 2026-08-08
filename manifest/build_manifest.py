"""
build_manifest.py — Phase 1 of the SER audit pipeline.

Scans the four Kaggle-attached datasets, extracts speaker ID and emotion
from filenames/paths, and writes a single manifest.csv.

Run on Kaggle with datasets attached, or locally by adjusting BASE_PATHS.

CRITICAL: This script is the single source of truth for the entire study.
If speaker_id is wrong here, every SI split is invalid. Verify the output
against the expected counts listed at the bottom of this file.
"""

import os
import csv
import wave
import contextlib
from pathlib import Path


# ──────────────────────────────────────────────────────────────────────
# Base paths (Kaggle layout). Adjust if running locally.
# ──────────────────────────────────────────────────────────────────────
BASE_PATHS = {
    "emodb":   "/kaggle/input/datasets/piyushagni5/berlin-database-of-emotional-speech-emodb/wav",
    "savee":   "/kaggle/input/datasets/ejlok1/surrey-audiovisual-expressed-emotion-savee/ALL",
    "tess":    "/kaggle/input/datasets/ejlok1/toronto-emotional-speech-set-tess/TESS Toronto emotional speech set data",
    # RAVDESS: use ONLY the root-level Actor_XX folders, NOT audio_speech_actors_01-24/
    "ravdess": "/kaggle/input/datasets/uwrfkaggler/ravdess-emotional-speech-audio",
}

OUTPUT_PATH = "manifest.csv"


# ──────────────────────────────────────────────────────────────────────
# EMO-DB
# Filename: 03a01Fa.wav
#   - chars [0:2]  = speaker ID (03, 08, 09, 10, 11, 12, 13, 14, 15, 16)
#   - char  [-2]   = emotion code (before last char)
# Emotion map from Berlin EmoDB documentation
# ──────────────────────────────────────────────────────────────────────
EMODB_EMOTION_MAP = {
    "W": "anger",
    "L": "boredom",
    "E": "disgust",
    "A": "fear",
    "F": "happiness",
    "T": "sadness",
    "N": "neutral",
}

# EMO-DB speaker genders (from documentation)
EMODB_GENDER = {
    "03": "M", "08": "F", "09": "F", "10": "M", "11": "M",
    "12": "M", "13": "F", "14": "F", "15": "M", "16": "F",
}


def parse_emodb(base_path):
    rows = []
    for fname in sorted(os.listdir(base_path)):
        if not fname.lower().endswith(".wav"):
            continue
        stem = fname.replace(".wav", "").replace(".WAV", "")
        speaker_id = stem[:2]
        # Emotion is the uppercase letter, second-to-last character
        emotion_code = stem[-2].upper()
        emotion = EMODB_EMOTION_MAP.get(emotion_code)
        if emotion is None:
            print(f"  [WARN] EMO-DB: unknown emotion code '{emotion_code}' in {fname}")
            continue
        gender = EMODB_GENDER.get(speaker_id, "U")
        filepath = os.path.join(base_path, fname)
        duration, sr = get_wav_info(filepath)
        rows.append({
            "filepath": filepath,
            "dataset": "emodb",
            "speaker_id": f"emodb_{speaker_id}",
            "gender": gender,
            "emotion": emotion,
            "duration_sec": duration,
            "sample_rate": sr,
        })
    return rows


# ──────────────────────────────────────────────────────────────────────
# SAVEE
# Filename: DC_a01.wav
#   - chars before '_' = speaker ID (DC, JE, JK, KL)
#   - letter(s) after '_' before digits = emotion code
# All 4 speakers are male.
# ──────────────────────────────────────────────────────────────────────
SAVEE_EMOTION_MAP = {
    "a":  "anger",
    "d":  "disgust",
    "f":  "fear",
    "h":  "happiness",
    "n":  "neutral",
    "sa": "sadness",
    "su": "surprise",
}


def parse_savee(base_path):
    rows = []
    for fname in sorted(os.listdir(base_path)):
        if not fname.lower().endswith(".wav"):
            continue
        # Format: DC_a01.wav or DC_sa01.wav
        parts = fname.replace(".wav", "").replace(".WAV", "").split("_")
        speaker_id = parts[0]
        # Emotion code: strip trailing digits from the second part
        emotion_part = parts[1]
        emotion_code = "".join(c for c in emotion_part if not c.isdigit())
        emotion = SAVEE_EMOTION_MAP.get(emotion_code)
        if emotion is None:
            print(f"  [WARN] SAVEE: unknown emotion code '{emotion_code}' in {fname}")
            continue
        filepath = os.path.join(base_path, fname)
        duration, sr = get_wav_info(filepath)
        rows.append({
            "filepath": filepath,
            "dataset": "savee",
            "speaker_id": f"savee_{speaker_id}",
            "gender": "M",  # all 4 SAVEE speakers are male
            "emotion": emotion,
            "duration_sec": duration,
            "sample_rate": sr,
        })
    return rows


# ──────────────────────────────────────────────────────────────────────
# TESS
# Structure: {base}/OAF_angry/OAF_back_angry.wav
#   - Folder prefix before '_' = speaker (OAF = older adult female,
#     YAF = younger adult female)
#   - Folder suffix after speaker prefix = emotion
# Only 2 speakers, both female.
#
# DEDUP: Only scan the top-level "TESS Toronto emotional speech set data/"
#        folder. Ignore the nested duplicate under "tess toronto emotional...".
# ──────────────────────────────────────────────────────────────────────
TESS_EMOTION_MAP = {
    "angry":              "anger",
    "disgust":            "disgust",
    "fear":               "fear",
    "happy":              "happiness",
    "neutral":            "neutral",
    "sad":                "sadness",
    "pleasant_surprise":  "surprise",
    "pleasant_surprised": "surprise",  # YAF variant spelling
}

TESS_GENDER = {"OAF": "F", "YAF": "F"}


def parse_tess(base_path):
    rows = []
    for folder_name in sorted(os.listdir(base_path)):
        folder_path = os.path.join(base_path, folder_name)
        if not os.path.isdir(folder_path):
            continue
        # Folder name like "OAF_angry" or "YAF_pleasant_surprised"
        # Speaker is the prefix before first '_'
        # Emotion is everything after the speaker prefix + '_'
        underscore_idx = folder_name.index("_")
        speaker_id = folder_name[:underscore_idx].upper()
        emotion_raw = folder_name[underscore_idx + 1:].lower()
        emotion = TESS_EMOTION_MAP.get(emotion_raw)
        if emotion is None:
            print(f"  [WARN] TESS: unknown emotion '{emotion_raw}' in folder {folder_name}")
            continue
        gender = TESS_GENDER.get(speaker_id, "F")
        for fname in sorted(os.listdir(folder_path)):
            if not fname.lower().endswith(".wav"):
                continue
            filepath = os.path.join(folder_path, fname)
            duration, sr = get_wav_info(filepath)
            rows.append({
                "filepath": filepath,
                "dataset": "tess",
                "speaker_id": f"tess_{speaker_id}",
                "gender": gender,
                "emotion": emotion,
                "duration_sec": duration,
                "sample_rate": sr,
            })
    return rows


# ──────────────────────────────────────────────────────────────────────
# RAVDESS
# Structure: {base}/Actor_01/03-01-01-01-01-01-01.wav
# Filename format: modality-channel-emotion-intensity-statement-rep-actor
#   - segment 7 (last) = actor ID (01-24)
#   - segment 3 = emotion code
# Odd actors = male, even actors = female (per RAVDESS documentation).
#
# DEDUP: Only scan root-level Actor_XX/ folders.
#        Skip 'audio_speech_actors_01-24/' subfolder entirely.
# ──────────────────────────────────────────────────────────────────────
RAVDESS_EMOTION_MAP = {
    "01": "neutral",
    "02": "calm",
    "03": "happiness",
    "04": "sadness",
    "05": "anger",
    "06": "fear",
    "07": "disgust",
    "08": "surprise",
}


def parse_ravdess(base_path):
    rows = []
    for actor_folder in sorted(os.listdir(base_path)):
        actor_path = os.path.join(base_path, actor_folder)
        if not os.path.isdir(actor_path):
            continue
        # DEDUP: skip the nested duplicate directory
        if actor_folder == "audio_speech_actors_01-24":
            continue
        if not actor_folder.startswith("Actor_"):
            continue
        actor_num = actor_folder.split("_")[1]  # "01", "02", etc.
        # Odd = male, even = female
        gender = "M" if int(actor_num) % 2 == 1 else "F"
        for fname in sorted(os.listdir(actor_path)):
            if not fname.lower().endswith(".wav"):
                continue
            segments = fname.replace(".wav", "").split("-")
            if len(segments) != 7:
                print(f"  [WARN] RAVDESS: unexpected format {fname}")
                continue
            emotion_code = segments[2]
            emotion = RAVDESS_EMOTION_MAP.get(emotion_code)
            if emotion is None:
                print(f"  [WARN] RAVDESS: unknown emotion code '{emotion_code}' in {fname}")
                continue
            filepath = os.path.join(actor_path, fname)
            duration, sr = get_wav_info(filepath)
            rows.append({
                "filepath": filepath,
                "dataset": "ravdess",
                "speaker_id": f"ravdess_{actor_num}",
                "gender": gender,
                "emotion": emotion,
                "duration_sec": duration,
                "sample_rate": sr,
            })
    return rows


# ──────────────────────────────────────────────────────────────────────
# Utility
# ──────────────────────────────────────────────────────────────────────
def get_wav_info(filepath):
    """Return (duration_seconds, sample_rate) for a WAV file."""
    try:
        with contextlib.closing(wave.open(filepath, "r")) as wf:
            frames = wf.getnframes()
            sr = wf.getframerate()
            duration = frames / float(sr) if sr > 0 else 0.0
            return round(duration, 3), sr
    except Exception as e:
        print(f"  [WARN] Could not read {filepath}: {e}")
        return 0.0, 0


# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────
def build_manifest():
    all_rows = []

    print("Parsing EMO-DB...")
    all_rows.extend(parse_emodb(BASE_PATHS["emodb"]))

    print("Parsing SAVEE...")
    all_rows.extend(parse_savee(BASE_PATHS["savee"]))

    print("Parsing TESS...")
    all_rows.extend(parse_tess(BASE_PATHS["tess"]))

    print("Parsing RAVDESS...")
    all_rows.extend(parse_ravdess(BASE_PATHS["ravdess"]))

    # Write CSV
    fieldnames = [
        "filepath", "dataset", "speaker_id", "gender",
        "emotion", "duration_sec", "sample_rate",
    ]
    with open(OUTPUT_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\nManifest written to {OUTPUT_PATH} ({len(all_rows)} rows)")

    # ── Verification ──
    print("\n" + "=" * 60)
    print("VERIFICATION — compare against expected counts")
    print("=" * 60)

    import collections
    by_dataset = collections.Counter(r["dataset"] for r in all_rows)
    for ds in ["emodb", "savee", "tess", "ravdess"]:
        speakers = set(r["speaker_id"] for r in all_rows if r["dataset"] == ds)
        emotions = set(r["emotion"] for r in all_rows if r["dataset"] == ds)
        count = by_dataset[ds]
        print(f"\n  {ds.upper()}")
        print(f"    Clips:    {count}")
        print(f"    Speakers: {len(speakers)} → {sorted(speakers)}")
        print(f"    Emotions: {len(emotions)} → {sorted(emotions)}")

    print("\n" + "=" * 60)
    print("EXPECTED COUNTS (reject manifest if these do not match)")
    print("=" * 60)
    print("  EMO-DB:   535 clips, 10 speakers (03,08,09,10,11,12,13,14,15,16), 7 emotions")
    print("  SAVEE:    480 clips,  4 speakers (DC,JE,JK,KL), 7 emotions")
    print("  TESS:   2800 clips,  2 speakers (OAF,YAF), 7 emotions")
    print("  RAVDESS: 1440 clips, 24 speakers (01-24), 8 emotions")
    print("=" * 60)


if __name__ == "__main__":
    build_manifest()
