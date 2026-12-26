"""Shared, reproducible data and result utilities for Brain MRI project.
All notebooks must use this module; run notebooks with project root as CWD or from their own folder.
"""
from pathlib import Path
import json, random
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
IMG_SIZE = 224
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
ROOT = Path(__file__).resolve().parent


def preprocess(rgb):
    """RGB image -> 224x224 RGB uint8; Gaussian blur + CLAHE shared by all models."""
    rgb = cv2.resize(np.asarray(rgb), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def get_split():
    """Return columns path,label,split. Accepts legacy filepath CSVs and normalizes paths."""
    csv = ROOT / "data" / "splits.csv"
    if not csv.exists():
        raise FileNotFoundError(
            f"Missing {csv}. Run member1_data_preprocessing.ipynb first, from top to bottom."
        )
    df = pd.read_csv(csv)
    path_col = "path" if "path" in df.columns else "filepath" if "filepath" in df.columns else None
    required = {"label", "split"}
    if path_col is None or not required.issubset(df.columns):
        raise ValueError("splits.csv must contain path (or filepath), label, and split columns")
    df = df.rename(columns={path_col: "path"}).copy()
    df["path"] = df["path"].astype(str).map(lambda p: str((ROOT / p).resolve()) if not Path(p).is_absolute() else p)
    df["label"] = df["label"].astype(str).str.lower().str.replace(" ", "", regex=False)
    df["split"] = df["split"].astype(str).str.lower()
    unknown = sorted(set(df.label) - set(CLASSES))
    if unknown:
        raise ValueError(f"Unknown labels in splits.csv: {unknown}")
    missing = [p for p in df.path if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} image paths in splits.csv do not exist. Example: {missing[0]}")
    if set(df.split) != {"train", "val", "test"}:
        raise ValueError("splits.csv must contain train, val, and test rows")
    return df.reset_index(drop=True)


def load_image(path):
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    bgr = cv2.imread(str(p))
    if bgr is None:
        raise ValueError(f"Cannot read image: {p}")
    return preprocess(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def save_results(name, **metrics):
    required = {"accuracy", "precision", "recall", "f1", "val_f1", "params", "size_mb", "train_time_s", "inference_ms"}
    missing = required - set(metrics)
    if missing:
        raise ValueError(f"Missing result fields for {name}: {sorted(missing)}")
    out = ROOT / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps({"model": name, "seed": SEED, **metrics}, indent=2))
