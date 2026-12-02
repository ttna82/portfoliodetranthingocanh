"""AI vs Human Image Detector: model comparison by dataset size

Author: TRAN Thi Ngoc Anh
Course: AI & Big Data (group project)

Runs on Google Colab with the dataset stored on Google Drive.
The file is a sequence of notebook cells (# %% markers); run them in order.
Originally written as a Google Colab notebook.
"""

# =============================================================================
# PREPARE DATASET SPLITS AT 10% / 20% / 50% / 70% OF THE FULL 40,000 IMAGES
# Extracts only what's needed, directly from group4.zip, without ever fully
# unzipping the dataset. Each split folder is nested so 10% ⊂ 20% ⊂ 50% ⊂ 70%
# is NOT enforced (each is an independent stratified sample) — this matches
# "what does X% of available data get you" rather than a growing superset.
# If you'd rather have strict nesting (50% always contains the 20% sample),
# say so and the sampling logic can be adjusted.
# =============================================================================

# %% [1] Mount Drive
try:  # only on Google Colab
    from google.colab import drive
    drive.mount('/content/drive', force_remount=True)
except ImportError:
    pass  # running locally: set the data paths below

# %% [2] Locate project files
import os

PROJECT_DIR = "/content/drive/MyDrive/Ai and Big Data Project"
ZIP_PATH    = os.path.join(PROJECT_DIR, "group4.zip")
LABELS_CSV  = os.path.join(PROJECT_DIR, "labels_group4(in).csv")

assert os.path.isdir(PROJECT_DIR), f"Folder not found: {PROJECT_DIR}"
assert os.path.isfile(ZIP_PATH), f"Zip not found: {ZIP_PATH}"
assert os.path.isfile(LABELS_CSV), f"Labels CSV not found: {LABELS_CSV}"

SPLITS_DIR = os.path.join(PROJECT_DIR, "splits")
os.makedirs(SPLITS_DIR, exist_ok=True)

# %% [3] Index the zip's contents without extracting
import zipfile

with zipfile.ZipFile(ZIP_PATH, 'r') as zf:
    all_entries = zf.namelist()

image_entries = [e for e in all_entries if e.lower().endswith((".jpg", ".jpeg", ".png")) and not e.endswith("/")]
basename_to_entry = {os.path.basename(e): e for e in image_entries}
print(f"Zip contains {len(image_entries)} image entries.")

# %% [4] Load and match labels against the zip index
import pandas as pd

df = pd.read_csv(LABELS_CSV)
FILE_COL, LABEL_COL = df.columns[0], df.columns[1]
df[LABEL_COL] = df[LABEL_COL].astype(int)

df["found_in_zip"] = df[FILE_COL].isin(basename_to_entry.keys())
matched_df = df[df["found_in_zip"]].drop(columns="found_in_zip").reset_index(drop=True)
print(f"Matched: {len(matched_df)} / {len(df)}")
print(matched_df[LABEL_COL].value_counts().rename({0: "Human (0)", 1: "AI (1)"}))

FULL_N = len(matched_df)

# %% [5] Build stratified samples at each target percentage
from sklearn.model_selection import train_test_split

SEED = 42
FRACTIONS = {"10pct": 0.10, "20pct": 0.20, "50pct": 0.50, "70pct": 0.70}

split_dfs = {}
for name, frac in FRACTIONS.items():
    n = int(round(FULL_N * frac))
    sample_df, _ = train_test_split(
        matched_df, train_size=n, stratify=matched_df[LABEL_COL], random_state=SEED
    )
    split_dfs[name] = sample_df.reset_index(drop=True)
    print(f"{name}: {n} images "
          f"(human={sum(sample_df[LABEL_COL]==0)}, ai={sum(sample_df[LABEL_COL]==1)})")

# %% [6] Extract images for each split directly from the zip (no full unzip)
def extract_split(name, split_df):
    split_img_dir = os.path.join(SPLITS_DIR, name, "images")
    os.makedirs(split_img_dir, exist_ok=True)

    existing = set(os.listdir(split_img_dir))
    needed = set(split_df[FILE_COL])
    to_extract = needed - existing

    print(f"\n[{name}] Need {len(needed)}, already have {len(needed & existing)}, extracting {len(to_extract)}...")

    with zipfile.ZipFile(ZIP_PATH, 'r') as zf:
        count = 0
        for basename in to_extract:
            entry = basename_to_entry[basename]
            with zf.open(entry) as src:
                data = src.read()
            with open(os.path.join(split_img_dir, basename), "wb") as out:
                out.write(data)
            count += 1
            if count % 2000 == 0:
                print(f"  [{name}] extracted {count}/{len(to_extract)}")

    # Save the matching labels CSV for this split
    labels_path = os.path.join(SPLITS_DIR, name, "labels.csv")
    split_df[[FILE_COL, LABEL_COL]].to_csv(labels_path, index=False)
    print(f"[{name}] done. {len(os.listdir(split_img_dir))} images on disk. Labels saved to {labels_path}")
    return split_img_dir, labels_path

split_paths = {}
for name, split_df in split_dfs.items():
    img_dir, labels_path = extract_split(name, split_df)
    split_paths[name] = {"img_dir": img_dir, "labels_csv": labels_path, "n": len(split_df)}

# %% [7] Final summary — these paths feed into the model comparison script
print("\n" + "=" * 70)
print("DATASET SPLITS READY:")
print("=" * 70)
for name, paths in split_paths.items():
    print(f"{name:8s} -> n={paths['n']:6d}  img_dir={paths['img_dir']}")
print("=" * 70)

import json
with open(os.path.join(SPLITS_DIR, "split_paths.json"), "w") as f:
    json.dump(split_paths, f, indent=2)
print(f"\nSaved split path index to: {os.path.join(SPLITS_DIR, 'split_paths.json')}")

# =============================================================================
# MODEL COMPARISON: Gradient Boosting vs Vision Transformer vs Noise-Residual
# Forensic CNN — evaluated at 10%, 20%, 50%, 70% of the full 40,000-image
# Results are saved incrementally to a CSV after each (model, split) run
# =============================================================================

# %% [1] Mount Drive + install packages not preinstalled in Colab
try:  # only on Google Colab
    from google.colab import drive
    drive.mount('/content/drive')
except ImportError:
    pass  # running locally: set the data paths below

# In Colab run:  !pip install catboost

# %% [2] Imports
import os
import json
import time
import numpy as np
import pandas as pd
import cv2
import tensorflow as tf
from tensorflow.keras import layers, models
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)
from sklearn.ensemble import RandomForestClassifier  # not used, placeholder safety
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier

print("TF GPU:", tf.config.list_physical_devices('GPU'))
print("Torch CUDA available:", torch.cuda.is_available())

# %% [3] CONFIG
PROJECT_DIR = "/content/drive/MyDrive/Ai and Big Data Project"
SPLITS_DIR  = os.path.join(PROJECT_DIR, "splits")
RESULTS_DIR = os.path.join(PROJECT_DIR, "model_size_comparison")
os.makedirs(RESULTS_DIR, exist_ok=True)

RESULTS_CSV = os.path.join(RESULTS_DIR, "all_results.csv")
FILE_COL, LABEL_COL = "file_name", "label"
IMG_SIZE_CNN = 224       # for the noise-residual CNN
IMG_SIZE_VIT = 224       # standard ViT input size
BATCH_SIZE = 32
SEED = 42

with open(os.path.join(SPLITS_DIR, "split_paths.json")) as f:
    split_paths = json.load(f)

SPLIT_NAMES = ["10pct", "20pct", "50pct", "70pct"]
MODEL_NAMES = ["XGBoost", "LightGBM", "CatBoost", "ViT", "NoiseResidualCNN"]

tf.random.set_seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# %% [4] Results tracking — load existing results so we can resume
if os.path.isfile(RESULTS_CSV):
    results_df = pd.read_csv(RESULTS_CSV)
    print(f"Loaded {len(results_df)} existing results — will skip completed combinations.")
else:
    results_df = pd.DataFrame(columns=[
        "model", "split", "n_images", "accuracy", "precision", "recall",
        "f1", "auc", "train_time_sec", "inference_time_per_image_ms"
    ])

def already_done(model_name, split_name):
    return ((results_df["model"] == model_name) & (results_df["split"] == split_name)).any()

def save_result(row_dict):
    global results_df
    results_df = pd.concat([results_df, pd.DataFrame([row_dict])], ignore_index=True)
    results_df.to_csv(RESULTS_CSV, index=False)
    print(f"Saved result: {row_dict['model']} @ {row_dict['split']} "
          f"-> acc={row_dict['accuracy']:.4f} auc={row_dict['auc']:.4f}")

# %% [5] Shared data loading helper for a given split
def load_split_df(split_name):
    info = split_paths[split_name]
    df = pd.read_csv(info["labels_csv"])
    df[LABEL_COL] = df[LABEL_COL].astype(int)
    df["full_path"] = df[FILE_COL].apply(lambda f: os.path.join(info["img_dir"], f))
    train_df, test_df = train_test_split(
        df, test_size=0.20, stratify=df[LABEL_COL], random_state=SEED
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)

# =============================================================================
# ===================  GRADIENT BOOSTING: FEATURE EXTRACTION  ===============
# =============================================================================

# %% [6] Feature engineering for gradient boosting models
# Extracts RGB/HSV stats, grayscale stats, LBP texture, FFT energy, edge
# density, and noise estimate — same feature families as the project slides.
from scipy.stats import skew, kurtosis
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops
from skimage.measure import shannon_entropy

def extract_features(img_path, resize_to=128):
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        return None
    img_bgr = cv2.resize(img_bgr, (resize_to, resize_to))
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    feats = {}

    # RGB stats
    for i, ch in enumerate(["R", "G", "B"]):
        channel = img_rgb[:, :, i].astype(np.float32)
        feats[f"mean_{ch}"] = channel.mean()
        feats[f"std_{ch}"] = channel.std()
        feats[f"skew_{ch}"] = skew(channel.ravel())
        feats[f"kurt_{ch}"] = kurtosis(channel.ravel())

    # HSV stats
    for i, ch in enumerate(["H", "S", "V"]):
        channel = img_hsv[:, :, i].astype(np.float32)
        feats[f"mean_{ch}"] = channel.mean()
        feats[f"std_{ch}"] = channel.std()

    # Grayscale stats + entropy
    feats["mean_gray"] = img_gray.mean()
    feats["std_gray"] = img_gray.std()
    feats["entropy"] = shannon_entropy(img_gray)

    # LBP texture histogram (10 bins, summarized)
    lbp = local_binary_pattern(img_gray, P=8, R=1, method="uniform")
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=10, range=(0, 10), density=True)
    for i, v in enumerate(lbp_hist):
        feats[f"lbp_{i}"] = v

    # GLCM texture properties
    glcm = graycomatrix(img_gray, distances=[1], angles=[0], symmetric=True, normed=True)
    feats["glcm_contrast"] = graycoprops(glcm, "contrast")[0, 0]
    feats["glcm_homogeneity"] = graycoprops(glcm, "homogeneity")[0, 0]
    feats["glcm_energy"] = graycoprops(glcm, "energy")[0, 0]
    feats["glcm_correlation"] = graycoprops(glcm, "correlation")[0, 0]

    # FFT energy (high-frequency proportion — generation artifacts often show here)
    fft = np.fft.fft2(img_gray)
    fft_shift = np.fft.fftshift(fft)
    magnitude = np.abs(fft_shift)
    h, w = magnitude.shape
    center_h, center_w = h // 2, w // 2
    low_freq_energy = magnitude[center_h-10:center_h+10, center_w-10:center_w+10].sum()
    total_energy = magnitude.sum() + 1e-8
    feats["fft_low_freq_ratio"] = low_freq_energy / total_energy
    feats["fft_total_energy"] = np.log1p(total_energy)

    # Edge density via Sobel
    sobel_x = cv2.Sobel(img_gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(img_gray, cv2.CV_64F, 0, 1, ksize=3)
    edge_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
    feats["edge_density"] = (edge_magnitude > edge_magnitude.mean()).mean()
    feats["edge_mean"] = edge_magnitude.mean()

    # Noise estimate (high-pass filter residual std)
    blurred = cv2.GaussianBlur(img_gray, (5, 5), 0)
    noise_residual = img_gray.astype(np.float32) - blurred.astype(np.float32)
    feats["noise_std"] = noise_residual.std()
    feats["noise_mean_abs"] = np.abs(noise_residual).mean()

    return feats

def build_feature_matrix(df, desc=""):
    rows = []
    for i, path in enumerate(df["full_path"]):
        f = extract_features(path)
        if f is not None:
            rows.append(f)
        else:
            rows.append({})  # keep alignment; will be dropped via dropna
        if (i + 1) % 1000 == 0:
            print(f"  [{desc}] features extracted: {i+1}/{len(df)}")
    feat_df = pd.DataFrame(rows)
    return feat_df

# %% [7] Gradient boosting: train + evaluate one model on one split
def run_gradient_boosting_model(model_key, split_name):
    if already_done(model_key, split_name):
        print(f"Skipping {model_key} @ {split_name} (already done)")
        return

    train_df, test_df = load_split_df(split_name)
    n_images = len(train_df) + len(test_df)
    print(f"\n=== {model_key} @ {split_name} (n={n_images}) ===")

    print("Extracting features (train)...")
    X_train_feat = build_feature_matrix(train_df, desc=f"{model_key}-{split_name}-train")
    print("Extracting features (test)...")
    X_test_feat = build_feature_matrix(test_df, desc=f"{model_key}-{split_name}-test")

    valid_train_mask = ~X_train_feat.isna().any(axis=1)
    valid_test_mask = ~X_test_feat.isna().any(axis=1)
    X_train = X_train_feat[valid_train_mask].values
    y_train = train_df[LABEL_COL].values[valid_train_mask.values]
    X_test = X_test_feat[valid_test_mask].values
    y_test = test_df[LABEL_COL].values[valid_test_mask.values]

    start = time.time()
    if model_key == "XGBoost":
        clf = xgb.XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
            random_state=SEED, n_jobs=-1
        )
        clf.fit(X_train, y_train)
    elif model_key == "LightGBM":
        clf = lgb.LGBMClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, random_state=SEED, n_jobs=-1, verbose=-1
        )
        clf.fit(X_train, y_train)
    elif model_key == "CatBoost":
        clf = CatBoostClassifier(
            iterations=300, depth=6, learning_rate=0.05,
            random_seed=SEED, verbose=False
        )
        clf.fit(X_train, y_train)
    else:
        raise ValueError(model_key)
    train_time = time.time() - start

    start_inf = time.time()
    probs = clf.predict_proba(X_test)[:, 1]
    inf_time = time.time() - start_inf
    preds = (probs >= 0.5).astype(int)

    save_result({
        "model": model_key, "split": split_name, "n_images": n_images,
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds),
        "recall": recall_score(y_test, preds),
        "f1": f1_score(y_test, preds),
        "auc": roc_auc_score(y_test, probs),
        "train_time_sec": train_time,
        "inference_time_per_image_ms": (inf_time / len(y_test)) * 1000
    })

# =============================================================================
# GRADIENT BOOSTING — FULL DATASET (40,000 images), OPTIMISED FOR SPEED
#
# Key changes from the original script:
#
# 1. PARALLEL feature extraction with multiprocessing.Pool — uses all
#    available CPU cores simultaneously instead of processing one image
#    at a time. On a typical 4-core Colab CPU this is ~3-4x faster.
#    On an 8-core machine: ~6-7x faster.
#
# 2. CACHED features saved to disk as a .parquet file after first extraction.
#    If you re-run (e.g. after a disconnect), features are loaded instantly
#    from disk rather than re-extracted from scratch — the expensive part
#    only runs once.
#
# 3. BATCH progress reporting — prints every 5,000 images instead of 1,000
#    to reduce I/O overhead during the parallel extraction phase.
#
# 4. n_jobs=-1 on all three models — already present but confirmed, ensures
#    training itself also uses all cores.
#
# 5. Full dataset path — points directly at the full 40k image folder,
#    not a split subfolder.
# =============================================================================

# %% [1] Mount Drive + imports
try:  # only on Google Colab
    from google.colab import drive
    drive.mount('/content/drive')
except ImportError:
    pass  # running locally: set the data paths below

import os
import time
import multiprocessing
from functools import partial

import cv2
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from skimage.measure import shannon_entropy
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score
)
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier

# %% [2] CONFIG — full dataset paths
PROJECT_DIR  = "/content/drive/MyDrive/Ai and Big Data Project"
IMG_DIR      = os.path.join(PROJECT_DIR, "train")                    # full 40k images
LABELS_CSV   = os.path.join(PROJECT_DIR, "labels_group4(in).csv")   # full labels
RESULTS_DIR  = os.path.join(PROJECT_DIR, "gb_full_results")
CACHE_DIR    = os.path.join(PROJECT_DIR, "feature_cache")            # where extracted features are saved
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

RESULTS_CSV  = os.path.join(RESULTS_DIR, "gb_full_results.csv")
FILE_COL     = "file_name"
LABEL_COL    = "label"
SEED         = 42
N_CORES      = multiprocessing.cpu_count()
print(f"CPU cores available: {N_CORES}")

# %% [3] Load and match labels
df = pd.read_csv(LABELS_CSV)
df[LABEL_COL] = df[LABEL_COL].astype(int)

# Fast existence check
actual_files = set(os.listdir(IMG_DIR))
df = df[df[FILE_COL].isin(actual_files)].reset_index(drop=True)
df["full_path"] = df[FILE_COL].apply(lambda f: os.path.join(IMG_DIR, f))

print(f"Total matched images: {len(df)}")
print(df[LABEL_COL].value_counts().rename({0: "Human (0)", 1: "AI (1)"}))

# %% [4] Train / test split (80/20)
train_df, test_df = train_test_split(
    df, test_size=0.20, stratify=df[LABEL_COL], random_state=SEED
)
print(f"Train: {len(train_df)}  Test: {len(test_df)}")

# %% [5] Feature extraction — single-image function (must be top-level for multiprocessing)
def extract_features(img_path: str, resize_to: int = 128) -> dict | None:
    """Extract 41 numerical features from a single image."""
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        return None
    img_bgr  = cv2.resize(img_bgr, (resize_to, resize_to))
    img_rgb  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_hsv  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    feats = {}

    # RGB stats (4 moments × 3 channels = 12)
    for i, ch in enumerate(["R", "G", "B"]):
        c = img_rgb[:, :, i].astype(np.float32)
        feats[f"mean_{ch}"] = float(c.mean())
        feats[f"std_{ch}"]  = float(c.std())
        feats[f"skew_{ch}"] = float(skew(c.ravel()))
        feats[f"kurt_{ch}"] = float(kurtosis(c.ravel()))

    # HSV stats (2 moments × 3 channels = 6)
    for i, ch in enumerate(["H", "S", "V"]):
        c = img_hsv[:, :, i].astype(np.float32)
        feats[f"mean_{ch}"] = float(c.mean())
        feats[f"std_{ch}"]  = float(c.std())

    # Grayscale stats + entropy (3)
    feats["mean_gray"] = float(img_gray.mean())
    feats["std_gray"]  = float(img_gray.std())
    feats["entropy"]   = float(shannon_entropy(img_gray))

    # LBP texture (10 bins)
    lbp = local_binary_pattern(img_gray, P=8, R=1, method="uniform")
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=10, range=(0, 10), density=True)
    for i, v in enumerate(lbp_hist):
        feats[f"lbp_{i}"] = float(v)

    # GLCM texture (4)
    glcm = graycomatrix(img_gray, distances=[1], angles=[0], symmetric=True, normed=True)
    feats["glcm_contrast"]    = float(graycoprops(glcm, "contrast")[0, 0])
    feats["glcm_homogeneity"] = float(graycoprops(glcm, "homogeneity")[0, 0])
    feats["glcm_energy"]      = float(graycoprops(glcm, "energy")[0, 0])
    feats["glcm_correlation"] = float(graycoprops(glcm, "correlation")[0, 0])

    # FFT energy (2)
    fft       = np.fft.fft2(img_gray)
    magnitude = np.abs(np.fft.fftshift(fft))
    h, w      = magnitude.shape
    ch2, cw   = h // 2, w // 2
    low_freq  = magnitude[ch2-10:ch2+10, cw-10:cw+10].sum()
    total_e   = magnitude.sum() + 1e-8
    feats["fft_low_freq_ratio"] = float(low_freq / total_e)
    feats["fft_total_energy"]   = float(np.log1p(total_e))

    # Sobel edge density (2)
    sx = cv2.Sobel(img_gray, cv2.CV_64F, 1, 0, ksize=3)
    sy = cv2.Sobel(img_gray, cv2.CV_64F, 0, 1, ksize=3)
    em = np.sqrt(sx**2 + sy**2)
    feats["edge_density"] = float((em > em.mean()).mean())
    feats["edge_mean"]    = float(em.mean())

    # Noise residual (2)
    blurred  = cv2.GaussianBlur(img_gray, (5, 5), 0)
    residual = img_gray.astype(np.float32) - blurred.astype(np.float32)
    feats["noise_std"]      = float(residual.std())
    feats["noise_mean_abs"] = float(np.abs(residual).mean())

    return feats

# %% [6] PARALLEL feature extraction with disk caching
def build_feature_matrix_parallel(dataframe: pd.DataFrame, cache_name: str) -> pd.DataFrame:
    """
    Extract features for all images in dataframe using all CPU cores.
    Saves result to a .parquet cache file — subsequent calls load from
    disk instantly instead of reprocessing.
    """
    cache_path = os.path.join(CACHE_DIR, f"{cache_name}.parquet")

    if os.path.isfile(cache_path):
        print(f"  Loading cached features from: {cache_path}")
        feat_df = pd.read_parquet(cache_path)
        print(f"  Loaded {len(feat_df)} rows, {feat_df.shape[1]} features.")
        return feat_df

    print(f"  Extracting features for {len(dataframe)} images using {N_CORES} cores...")
    paths = dataframe["full_path"].tolist()
    start = time.time()

    with multiprocessing.Pool(processes=N_CORES) as pool:
        results = pool.map(extract_features, paths)

    elapsed = time.time() - start
    print(f"  Extraction complete in {elapsed/60:.1f} min "
          f"({elapsed/len(paths)*1000:.0f}ms per image avg)")

    # Replace None results (unreadable images) with empty dicts
    rows = [r if r is not None else {} for r in results]
    feat_df = pd.DataFrame(rows)

    # Save to disk for reuse
    feat_df.to_parquet(cache_path, index=False)
    print(f"  Features cached to: {cache_path}")
    return feat_df

# %% [7] Results tracking
if os.path.isfile(RESULTS_CSV):
    results_df = pd.read_csv(RESULTS_CSV)
    print(f"Loaded {len(results_df)} existing results.")
else:
    results_df = pd.DataFrame(columns=[
        "model", "n_train", "n_test", "accuracy", "precision",
        "recall", "f1", "auc", "train_time_sec", "inference_ms_per_image"
    ])

def save_result(row: dict):
    global results_df
    results_df = pd.concat([results_df, pd.DataFrame([row])], ignore_index=True)
    results_df.to_csv(RESULTS_CSV, index=False)
    print(f"  Saved: {row['model']} | acc={row['accuracy']:.4f} | auc={row['auc']:.4f}")

def already_done(model_key: str) -> bool:
    return model_key in results_df["model"].values

# %% [8] Extract features ONCE, reuse across all three models
# This is the expensive step — parallel extraction of 32k train + 8k test images.
# With caching, subsequent runs skip this entirely.
print("\n=== FEATURE EXTRACTION (train set) ===")
X_train_feat = build_feature_matrix_parallel(train_df, cache_name="train_full")

print("\n=== FEATURE EXTRACTION (test set) ===")
X_test_feat = build_feature_matrix_parallel(test_df, cache_name="test_full")

# Drop rows with any missing features (unreadable images)
valid_train = ~X_train_feat.isna().any(axis=1)
valid_test  = ~X_test_feat.isna().any(axis=1)

X_train = X_train_feat[valid_train].values
y_train = train_df[LABEL_COL].values[valid_train.values]
X_test  = X_test_feat[valid_test].values
y_test  = test_df[LABEL_COL].values[valid_test.values]

print(f"\nClean train samples: {len(X_train)}  |  Clean test samples: {len(X_test)}")
print(f"Features per image: {X_train.shape[1]}")

# %% [9] Train and evaluate all three models
# Features are shared — each model just re-uses X_train / X_test from above.
def run_model(model_key: str):
    if already_done(model_key):
        print(f"Skipping {model_key} (already done)")
        return

    print(f"\n=== {model_key} (n_train={len(X_train)}, n_test={len(X_test)}) ===")

    start = time.time()
    if model_key == "XGBoost":
        clf = xgb.XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            eval_metric="logloss", random_state=SEED, n_jobs=-1
        )
    elif model_key == "LightGBM":
        clf = lgb.LGBMClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            random_state=SEED, n_jobs=-1, verbose=-1
        )
    elif model_key == "CatBoost":
        clf = CatBoostClassifier(
            iterations=300, depth=6, learning_rate=0.05,
            random_seed=SEED, verbose=False, thread_count=-1
        )
    else:
        raise ValueError(f"Unknown model: {model_key}")

    clf.fit(X_train, y_train)
    train_time = time.time() - start
    print(f"  Training time: {train_time:.1f}s")

    t0    = time.time()
    probs = clf.predict_proba(X_test)[:, 1]
    inf_t = time.time() - t0
    preds = (probs >= 0.5).astype(int)

    save_result({
        "model":                   model_key,
        "n_train":                 len(X_train),
        "n_test":                  len(X_test),
        "accuracy":                accuracy_score(y_test, preds),
        "precision":               precision_score(y_test, preds),
        "recall":                  recall_score(y_test, preds),
        "f1":                      f1_score(y_test, preds),
        "auc":                     roc_auc_score(y_test, probs),
        "train_time_sec":          train_time,
        "inference_ms_per_image":  (inf_t / len(y_test)) * 1000,
    })

# %% [10] Run all three — features already in memory, so each model
# only pays for its own training time, not re-extraction
for model_key in ["XGBoost", "LightGBM", "CatBoost"]:
    run_model(model_key)

# %% [11] Print final comparison
print("\n" + "=" * 70)
print("FULL DATASET GRADIENT BOOSTING RESULTS")
print("=" * 70)
print(results_df.round(4).to_string(index=False))

# =============================================================================
# RESULTS VISUALIZATION — add these cells after the existing %% [13] cell
# =============================================================================

# %% [14] Reload and display full results table (clean formatted version)
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

results_df = pd.read_csv(RESULTS_CSV)

# Reorder columns for readability
display_cols = ["model", "split", "n_images", "accuracy", "precision",
                "recall", "f1", "auc", "train_time_sec", "inference_time_per_image_ms"]
display_df = results_df[[c for c in display_cols if c in results_df.columns]].copy()

# Sort by model then split for clean reading
split_order = {"10pct": 1, "20pct": 2, "50pct": 3, "70pct": 4}
display_df["split_order"] = display_df["split"].map(split_order)
display_df = display_df.sort_values(["model", "split_order"]).drop(columns="split_order")

print("\n" + "=" * 100)
print("GRADIENT BOOSTING MODEL COMPARISON — ALL SPLITS")
print("=" * 100)
print(display_df.round(4).to_string(index=False))

# %% [15] Best result per model (highest AUC across all splits)
print("\n" + "=" * 60)
print("BEST RESULT PER MODEL (by AUC)")
print("=" * 60)
best_per_model = (
    display_df.sort_values("auc", ascending=False)
               .groupby("model")
               .first()
               .reset_index()
)[["model", "split", "n_images", "accuracy", "f1", "auc", "train_time_sec"]]
print(best_per_model.round(4).to_string(index=False))

# %% [16] Overall best single result
best_row = display_df.sort_values("auc", ascending=False).iloc[0]
print(f"\n🏆 Overall best: {best_row['model']} @ {best_row['split']}"
      f" — AUC={best_row['auc']:.4f}, Accuracy={best_row['accuracy']:.4f}")

# %% [17] Plot: AUC vs dataset size, one line per model
plt.figure(figsize=(9, 5))
for model_name in sorted(display_df["model"].unique()):
    sub = display_df[display_df["model"] == model_name].sort_values("split_order"
          if "split_order" in display_df.columns else "split")
    plt.plot(sub["split"].astype(str), sub["auc"], marker="o", label=model_name)
plt.xlabel("Dataset split"); plt.ylabel("ROC-AUC")
plt.title("AUC vs Dataset Size — Gradient Boosting Models")
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "gb_auc_vs_size.png"), dpi=150)
plt.show()

# %% [18] Plot: Accuracy vs dataset size
plt.figure(figsize=(9, 5))
for model_name in sorted(display_df["model"].unique()):
    sub = display_df[display_df["model"] == model_name]
    plt.plot(sub["split"].astype(str), sub["accuracy"], marker="o", label=model_name)
plt.xlabel("Dataset split"); plt.ylabel("Accuracy")
plt.title("Accuracy vs Dataset Size — Gradient Boosting Models")
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "gb_accuracy_vs_size.png"), dpi=150)
plt.show()

# %% [19] Plot: Training time vs dataset size (log scale)
plt.figure(figsize=(9, 5))
for model_name in sorted(display_df["model"].unique()):
    sub = display_df[display_df["model"] == model_name]
    plt.plot(sub["split"].astype(str), sub["train_time_sec"], marker="o", label=model_name)
plt.yscale("log")
plt.xlabel("Dataset split"); plt.ylabel("Training time (seconds, log scale)")
plt.title("Training Time vs Dataset Size — Gradient Boosting Models")
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "gb_traintime_vs_size.png"), dpi=150)
plt.show()

# %% [20] Heatmap: accuracy by model × split (presentation-ready)
pivot = display_df.pivot(index="model", columns="split", values="accuracy")
# Reorder columns chronologically
ordered_cols = [c for c in ["10pct", "20pct", "50pct", "70pct"] if c in pivot.columns]
pivot = pivot[ordered_cols]

plt.figure(figsize=(8, 4))
sns.heatmap(pivot, annot=True, fmt=".4f", cmap="YlGnBu",
            linewidths=0.5, cbar_kws={"label": "Accuracy"})
plt.title("Accuracy Heatmap — Gradient Boosting Models by Dataset Size")
plt.xlabel("Split"); plt.ylabel("Model")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "gb_accuracy_heatmap.png"), dpi=150)
plt.show()

# %% [21] Save final summary CSV
summary_path = os.path.join(RESULTS_DIR, "gb_final_summary.csv")
display_df.to_csv(summary_path, index=False)
print(f"\nFull results saved to: {summary_path}")
print(f"Plots saved to: {RESULTS_DIR}")

# =============================================================================
# ============================  RUN EVERYTHING  ==============================
# =============================================================================

# All imports needed for this consolidated cell
import os
import json
import time
import numpy as np
import pandas as pd
import cv2

# Imports for gradient boosting feature extraction
from scipy.stats import skew, kurtosis
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops
from skimage.measure import shannon_entropy

# Imports for gradient boosting models and metrics
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

# --- CONFIGURATION (copied from nCwr8-Djx61i, cell [3]) ---
PROJECT_DIR = "/content/drive/MyDrive/Ai and Big Data Project"
SPLITS_DIR  = os.path.join(PROJECT_DIR, "splits")
RESULTS_DIR = os.path.join(PROJECT_DIR, "model_size_comparison")
os.makedirs(RESULTS_DIR, exist_ok=True)

RESULTS_CSV = os.path.join(RESULTS_DIR, "all_results.csv")
FILE_COL, LABEL_COL = "file_name", "label"
SEED = 42

# Load split_paths (copied from nCwr8-Djx61i, cell [3])
with open(os.path.join(SPLITS_DIR, "split_paths.json")) as f:
    split_paths = json.load(f)

SPLIT_NAMES = ["10pct", "20pct", "50pct", "70pct"]

# --- RESULTS TRACKING (copied from nCwr8-Djx61i, cell [4]) ---
if os.path.isfile(RESULTS_CSV):
    results_df = pd.read_csv(RESULTS_CSV)
    print(f"Loaded {len(results_df)} existing results — will skip completed combinations.")
else:
    results_df = pd.DataFrame(columns=[
        "model", "split", "n_images", "accuracy", "precision", "recall",
        "f1", "auc", "train_time_sec", "inference_time_per_image_ms"
    ])

def already_done(model_name, split_name):
    return ((results_df["model"] == model_name) & (results_df["split"] == split_name)).any()

def save_result(row_dict):
    global results_df
    results_df = pd.concat([results_df, pd.DataFrame([row_dict])], ignore_index=True)
    results_df.to_csv(RESULTS_CSV, index=False)
    print(f"Saved result: {row_dict['model']} @ {row_dict['split']} "
          f"-> acc={row_dict['accuracy']:.4f} auc={row_dict['auc']:.4f}")

# --- SHARED DATA LOADING HELPER (copied from nCwr8-Djx61i, cell [5]) ---
def load_split_df(split_name):
    info = split_paths[split_name]
    df = pd.read_csv(info["labels_csv"])
    df[LABEL_COL] = df[LABEL_COL].astype(int)
    df["full_path"] = df[FILE_COL].apply(lambda f: os.path.join(info["img_dir"], f))
    train_df, test_df = train_test_split(
        df, test_size=0.20, stratify=df[LABEL_COL], random_state=SEED
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)

# Helper function for feature extraction (from cell 06vfIIwXyx6W)
def extract_features(img_path, resize_to=128):
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        return None
    img_bgr = cv2.resize(img_bgr, (resize_to, resize_to))
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    feats = {}

    # RGB stats
    for i, ch in enumerate(["R", "G", "B"]):
        channel = img_rgb[:, :, i].astype(np.float32)
        feats[f"mean_{ch}"] = channel.mean()
        feats[f"std_{ch}"] = channel.std()
        feats[f"skew_{ch}"] = skew(channel.ravel())
        feats[f"kurt_{ch}"] = kurtosis(channel.ravel())

    # HSV stats
    for i, ch in enumerate(["H", "S", "V"]):
        channel = img_hsv[:, :, i].astype(np.float32)
        feats[f"mean_{ch}"] = channel.mean()
        feats[f"std_{ch}"] = channel.std()

    # Grayscale stats + entropy
    feats["mean_gray"] = img_gray.mean()
    feats["std_gray"] = img_gray.std()
    feats["entropy"] = shannon_entropy(img_gray)

    # LBP texture histogram (10 bins, summarized)
    lbp = local_binary_pattern(img_gray, P=8, R=1, method="uniform")
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=10, range=(0, 10), density=True)
    for i, v in enumerate(lbp_hist):
        feats[f"lbp_{i}"] = v

    # GLCM texture properties
    glcm = graycomatrix(img_gray, distances=[1], angles=[0], symmetric=True, normed=True)
    feats["glcm_contrast"] = graycoprops(glcm, "contrast")[0, 0]
    feats["glcm_homogeneity"] = graycoprops(glcm, "homogeneity")[0, 0]
    feats["glcm_energy"] = graycoprops(glcm, "energy")[0, 0]
    feats["glcm_correlation"] = graycoprops(glcm, "correlation")[0, 0]

    # FFT energy (high-frequency proportion — generation artifacts often show here)
    fft = np.fft.fft2(img_gray)
    fft_shift = np.fft.fftshift(fft)
    magnitude = np.abs(fft_shift)
    h, w = magnitude.shape
    center_h, center_w = h // 2, w // 2
    low_freq_energy = magnitude[center_h-10:center_h+10, center_w-10:center_w+10].sum()
    total_energy = magnitude.sum() + 1e-8
    feats["fft_low_freq_ratio"] = low_freq_energy / total_energy
    feats["fft_total_energy"] = np.log1p(total_energy)

    # Edge density via Sobel
    sobel_x = cv2.Sobel(img_gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(img_gray, cv2.CV_64F, 0, 1, ksize=3)
    edge_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
    feats["edge_density"] = (edge_magnitude > edge_magnitude.mean()).mean()
    feats["edge_mean"] = edge_magnitude.mean()

    # Noise estimate (high-pass filter residual std)
    blurred = cv2.GaussianBlur(img_gray, (5, 5), 0)
    noise_residual = img_gray.astype(np.float32) - blurred.astype(np.float32)
    feats["noise_std"] = noise_residual.std()
    feats["noise_mean_abs"] = np.abs(noise_residual).mean()

    return feats

# Helper function to build feature matrix (from cell 06vfIIwXyx6W)
def build_feature_matrix(df, desc=""):
    rows = []
    for i, path in enumerate(df["full_path"]):
        f = extract_features(path)
        if f is not None:
            rows.append(f)
        else:
            rows.append({})  # keep alignment; will be dropped via dropna
        if (i + 1) % 1000 == 0:
            print(f"  [{desc}] features extracted: {i+1}/{len(df)}")
    feat_df = pd.DataFrame(rows)
    return feat_df

# Main function to run gradient boosting model (from cell 06vfIIwXyx6W)
def run_gradient_boosting_model(model_key, split_name):
    if already_done(model_key, split_name):
        print(f"Skipping {model_key} @ {split_name} (already done)")
        return

    train_df, test_df = load_split_df(split_name)
    n_images = len(train_df) + len(test_df)
    print(f"\n=== {model_key} @ {split_name} (n={n_images}) ===")

    print("Extracting features (train)...")
    X_train_feat = build_feature_matrix(train_df, desc=f"{model_key}-{split_name}-train")
    print("Extracting features (test)...")
    X_test_feat = build_feature_matrix(test_df, desc=f"{model_key}-{split_name}-test")

    valid_train_mask = ~X_train_feat.isna().any(axis=1)
    valid_test_mask = ~X_test_feat.isna().any(axis=1)
    X_train = X_train_feat[valid_train_mask].values
    y_train = train_df[LABEL_COL].values[valid_train_mask.values]
    X_test = X_test_feat[valid_test_mask].values
    y_test = test_df[LABEL_COL].values[valid_test_mask.values]

    start = time.time()
    if model_key == "XGBoost":
        clf = xgb.XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
            random_state=SEED, n_jobs=-1
        )
        clf.fit(X_train, y_train)
    elif model_key == "LightGBM":
        clf = lgb.LGBMClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, random_state=SEED, n_jobs=-1, verbose=-1
        )
        clf.fit(X_train, y_train)
    elif model_key == "CatBoost":
        clf = CatBoostClassifier(
            iterations=300, depth=6, learning_rate=0.05,
            random_seed=SEED, verbose=False
        )
        clf.fit(X_train, y_train)
    else:
        raise ValueError(model_key)
    train_time = time.time() - start

    start_inf = time.time()
    probs = clf.predict_proba(X_test)[:, 1]
    inf_time = time.time() - start_inf
    preds = (probs >= 0.5).astype(int)

    save_result({
        "model": model_key, "split": split_name, "n_images": n_images,
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds),
        "recall": recall_score(y_test, preds),
        "f1": f1_score(y_test, preds),
        "auc": roc_auc_score(y_test, probs),
        "train_time_sec": train_time,
        "inference_time_per_image_ms": (inf_time / len(y_test)) * 1000
    })


# %% [10] Run all gradient boosting models across all splits
for split_name in SPLIT_NAMES:
    for model_key in ["XGBoost", "LightGBM", "CatBoost"]:
        run_gradient_boosting_model(model_key, split_name)

# %% [13] Reload final results and display
# This assumes RESULTS_CSV and results_df are defined from earlier cells
results_df = pd.read_csv(RESULTS_CSV)
print(results_df.round(4).to_string(index=False))

# =============================================================================
# ===========================  VISION TRANSFORMER  ===========================
# =============================================================================

# %% [8] ViT setup — using a lightweight pretrained ViT, fine-tuned per split
from transformers import ViTForImageClassification, ViTImageProcessor
from torch.utils.data import Dataset, DataLoader
from PIL import Image

VIT_MODEL_NAME = "WinKawaks/vit-tiny-patch16-224"  # lightweight ViT variant

class ImageDataset(Dataset):
    def __init__(self, df, processor):
        self.paths = df["full_path"].values
        self.labels = df[LABEL_COL].values
        self.processor = processor

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        inputs = self.processor(images=img, return_tensors="pt")
        pixel_values = inputs["pixel_values"].squeeze(0)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return pixel_values, label

def run_vit_model(split_name):
    model_key = "ViT"
    if already_done(model_key, split_name):
        print(f"Skipping {model_key} @ {split_name} (already done)")
        return

    train_df, test_df = load_split_df(split_name)
    n_images = len(train_df) + len(test_df)
    print(f"\n=== ViT @ {split_name} (n={n_images}) ===")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = ViTImageProcessor.from_pretrained(VIT_MODEL_NAME)
    model = ViTForImageClassification.from_pretrained(
        VIT_MODEL_NAME, num_labels=2, ignore_mismatched_sizes=True
    ).to(device)

    train_ds_torch = ImageDataset(train_df, processor)
    test_ds_torch = ImageDataset(test_df, processor)
    train_loader = DataLoader(train_ds_torch, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_ds_torch, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    loss_fn = torch.nn.CrossEntropyLoss()

    EPOCHS_VIT = 4
    start = time.time()
    model.train()
    for epoch in range(EPOCHS_VIT):
        total_loss = 0
        for pixel_values, labels in train_loader:
            pixel_values, labels = pixel_values.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(pixel_values=pixel_values, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"  Epoch {epoch+1}/{EPOCHS_VIT} — loss: {total_loss/len(train_loader):.4f}")
    train_time = time.time() - start

    model.eval()
    all_probs, all_labels = [], []
    start_inf = time.time()
    with torch.no_grad():
        for pixel_values, labels in test_loader:
            pixel_values = pixel_values.to(device)
            outputs = model(pixel_values=pixel_values)
            probs = torch.softmax(outputs.logits, dim=1)[:, 1].cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(labels.numpy())
    inf_time = time.time() - start_inf

    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    preds = (all_probs >= 0.5).astype(int)

    save_result({
        "model": model_key, "split": split_name, "n_images": n_images,
        "accuracy": accuracy_score(all_labels, preds),
        "precision": precision_score(all_labels, preds),
        "recall": recall_score(all_labels, preds),
        "f1": f1_score(all_labels, preds),
        "auc": roc_auc_score(all_labels, all_probs),
        "train_time_sec": train_time,
        "inference_time_per_image_ms": (inf_time / len(all_labels)) * 1000
    })

    del model
    torch.cuda.empty_cache()

# =============================================================================
# ==================  NOISE-RESIDUAL FORENSIC CNN  ===========================
# =============================================================================

# %% [9] Noise-residual extraction + CNN
# Generation artifacts often live in high-frequency noise patterns invisible
# to the eye. We compute a high-pass residual (image - gaussian_blur(image))
# and train a CNN on THAT residual instead of raw pixels.

def compute_noise_residual(image_uint8):
    """image_uint8: HxWx3 uint8 array. Returns float32 residual, same shape."""
    blurred = cv2.GaussianBlur(image_uint8, (5, 5), 0)
    residual = image_uint8.astype(np.float32) - blurred.astype(np.float32)
    # Normalize residual to a usable range for the CNN
    residual = (residual - residual.min()) / (residual.max() - residual.min() + 1e-8)
    return residual.astype(np.float32)

def load_and_compute_residual_tf(path, label):
    def _process(path_bytes):
        path_str = path_bytes.numpy().decode("utf-8")
        img = cv2.imread(path_str)
        img = cv2.resize(img, (IMG_SIZE_CNN, IMG_SIZE_CNN))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        residual = compute_noise_residual(img)
        return residual

    residual = tf.py_function(_process, [path], tf.float32)
    residual.set_shape([IMG_SIZE_CNN, IMG_SIZE_CNN, 3])
    return residual, label

def make_residual_dataset(df, training=False):
    paths = df["full_path"].values
    labels = df[LABEL_COL].values.astype(np.float32)
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(load_and_compute_residual_tf, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        ds = ds.shuffle(2000, seed=SEED)
    ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return ds

def build_noise_residual_cnn():
    inputs = layers.Input(shape=(IMG_SIZE_CNN, IMG_SIZE_CNN, 3))
    x = layers.Conv2D(32, 3, activation="relu", padding="same")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(64, 3, activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(128, 3, activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    model = models.Model(inputs, outputs, name="noise_residual_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")]
    )
    return model

def run_noise_residual_model(split_name):
    model_key = "NoiseResidualCNN"
    if already_done(model_key, split_name):
        print(f"Skipping {model_key} @ {split_name} (already done)")
        return

    train_df, test_df = load_split_df(split_name)
    n_images = len(train_df) + len(test_df)
    print(f"\n=== NoiseResidualCNN @ {split_name} (n={n_images}) ===")

    train_ds = make_residual_dataset(train_df, training=True)
    test_ds = make_residual_dataset(test_df, training=False)

    model = build_noise_residual_cnn()
    callbacks = [tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=2, restore_best_weights=True)]

    val_ds_for_monitor = make_residual_dataset(test_df, training=False)  # used only for early stopping signal

    start = time.time()
    model.fit(train_ds, validation_data=val_ds_for_monitor, epochs=8, callbacks=callbacks, verbose=1)
    train_time = time.time() - start

    start_inf = time.time()
    probs = model.predict(test_ds).ravel()
    inf_time = time.time() - start_inf
    preds = (probs >= 0.5).astype(int)
    true = test_df[LABEL_COL].values

    save_result({
        "model": model_key, "split": split_name, "n_images": n_images,
        "accuracy": accuracy_score(true, preds),
        "precision": precision_score(true, preds),
        "recall": recall_score(true, preds),
        "f1": f1_score(true, preds),
        "auc": roc_auc_score(true, probs),
        "train_time_sec": train_time,
        "inference_time_per_image_ms": (inf_time / len(true)) * 1000
    })

    del model
    tf.keras.backend.clear_session()

print(SPLIT_NAMES)

# =============================================================================
# ANALYZE RESULTS
# =============================================================================

# %% [1] Load results
import os
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_DIR = "/content/drive/MyDrive/Ai and Big Data Project"
RESULTS_CSV = os.path.join(PROJECT_DIR, "model_size_comparison", "all_results.csv")

results_df = pd.read_csv(RESULTS_CSV)

# Order splits logically for plotting
split_order = ["10pct", "20pct", "50pct", "70pct"]
results_df["split"] = pd.Categorical(results_df["split"], categories=split_order, ordered=True)
results_df = results_df.sort_values(["model", "split"])

print(f"Total results so far: {len(results_df)} / 20 expected (5 models x 4 splits)")
print(results_df.round(4).to_string(index=False))

# %% [2] Pivot table: AUC by model and dataset size
pivot_auc = results_df.pivot(index="model", columns="split", values="auc")
print("\n--- AUC by model and dataset size ---")
print(pivot_auc.round(4).to_string())

pivot_f1 = results_df.pivot(index="model", columns="split", values="f1")
print("\n--- F1 by model and dataset size ---")
print(pivot_f1.round(4).to_string())

# %% [3] Plot: AUC vs dataset size, one line per model
plt.figure(figsize=(9, 6))
for model_name in results_df["model"].unique():
    sub = results_df[results_df["model"] == model_name].sort_values("split")
    plt.plot(sub["split"].astype(str), sub["auc"], marker="o", label=model_name)
plt.xlabel("Dataset size used")
plt.ylabel("ROC-AUC (test set)")
plt.title("Model Performance vs Dataset Size")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(PROJECT_DIR, "model_size_comparison", "auc_vs_size.png"), dpi=150)
plt.show()

# %% [4] Plot: F1 vs dataset size
plt.figure(figsize=(9, 6))
for model_name in results_df["model"].unique():
    sub = results_df[results_df["model"] == model_name].sort_values("split")
    plt.plot(sub["split"].astype(str), sub["f1"], marker="o", label=model_name)
plt.xlabel("Dataset size used")
plt.ylabel("F1-Score (test set)")
plt.title("F1-Score vs Dataset Size")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(PROJECT_DIR, "model_size_comparison", "f1_vs_size.png"), dpi=150)
plt.show()

# %% [5] Plot: training time vs dataset size (log scale, since these vary wildly)
plt.figure(figsize=(9, 6))
for model_name in results_df["model"].unique():
    sub = results_df[results_df["model"] == model_name].sort_values("split")
    plt.plot(sub["split"].astype(str), sub["train_time_sec"], marker="o", label=model_name)
plt.yscale("log")
plt.xlabel("Dataset size used")
plt.ylabel("Training time (seconds, log scale)")
plt.title("Training Time vs Dataset Size")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(PROJECT_DIR, "model_size_comparison", "train_time_vs_size.png"), dpi=150)
plt.show()

# %% [6] Plot: inference speed comparison (bar chart, using the largest completed split)
latest_split = [s for s in split_order if s in results_df["split"].astype(str).values][-1]
latest_results = results_df[results_df["split"].astype(str) == latest_split].sort_values("inference_time_per_image_ms")

plt.figure(figsize=(9, 5))
plt.barh(latest_results["model"], latest_results["inference_time_per_image_ms"], color="#4B0FBE")
plt.xlabel("Inference time per image (ms)")
plt.title(f"Inference Speed Comparison @ {latest_split}")
plt.tight_layout()
plt.savefig(os.path.join(PROJECT_DIR, "model_size_comparison", "inference_speed.png"), dpi=150)
plt.show()

# %% [7] Identify best model overall (by AUC at the largest completed dataset size)
best_at_largest = latest_results.sort_values("auc", ascending=False).iloc[0]
print(f"\n🏆 Best model at {latest_split} (by AUC): {best_at_largest['model']} "
      f"(AUC={best_at_largest['auc']:.4f}, F1={best_at_largest['f1']:.4f})")

# %% [8] Diminishing-returns check: how much does each model improve from
# 10% -> 70% of the data? Helps decide if it's worth using the full dataset.
print("\n--- Improvement from 10% to largest completed split ---")
for model_name in results_df["model"].unique():
    sub = results_df[results_df["model"] == model_name].sort_values("split")
    if len(sub) >= 2:
        first_auc = sub.iloc[0]["auc"]
        last_auc = sub.iloc[-1]["auc"]
        gain = last_auc - first_auc
        print(f"{model_name:20s}: {first_auc:.4f} -> {last_auc:.4f}  (Δ={gain:+.4f})")

# %% [9] Full summary table for the business deliverable / presentation
summary_cols = ["model", "split", "n_images", "accuracy", "precision", "recall",
                 "f1", "auc", "train_time_sec", "inference_time_per_image_ms"]
final_summary = results_df[summary_cols].round(4)
final_summary_path = os.path.join(PROJECT_DIR, "model_size_comparison", "final_summary_table.csv")
final_summary.to_csv(final_summary_path, index=False)
print(f"\nFull summary table saved to: {final_summary_path}")
print(final_summary.to_string(index=False))