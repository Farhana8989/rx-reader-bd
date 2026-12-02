"""Phase 6: one table of word crops for OCR training and evaluation.

Every row: source, split, text, and either image `path` or PNG `bytes`.

Splits
  synth  synthetic images (pre-training only)
  train  RxHandBD train (90%) + BD Prescription train
  val    RxHandBD train (10%, held out) + BD Prescription validation
  test   RxHandBD test + BD Prescription test   (never used for training or model selection)
"""

from __future__ import annotations

import re

import pandas as pd

from . import config

BAD_LABEL = re.compile(r"\?")


def clean_label(text: str) -> str | None:
    """Keep the writer's spelling and case; drop labels the annotators couldn't read."""
    t = re.sub(r"\s+", " ", str(text)).strip()
    if not t or BAD_LABEL.search(t) or t.lower() == "nan":
        return None
    return t


def bd_prescription() -> pd.DataFrame:
    parts = []
    for split, name in [("train", "train"), ("val", "validation"), ("test", "test")]:
        df = pd.read_parquet(config.BD_PRESCRIPTION_DIR / f"{name}.parquet",
                             columns=["image", "medicine_name"])
        parts.append(pd.DataFrame({
            "source": "bd_prescription", "split": split, "text": df.medicine_name.str.strip(),
            "bytes": df.image.map(lambda x: x["bytes"] if isinstance(x, dict) else x),
            "path": None}))
    return pd.concat(parts, ignore_index=True)


def rxhandbd(val_fraction: float = 0.1, seed: int = 0) -> pd.DataFrame:
    root = config.RXHANDBD_DIR / "RxHandBD-ML"
    parts = []
    for split, folder, labels in [("train", "Train_Set", "Train_Label.csv"),
                                  ("test", "Test_Set", "Test_Label.csv")]:
        df = pd.read_csv(root / labels)
        parts.append(pd.DataFrame({
            "source": "rxhandbd", "split": split, "text": df.Text.map(clean_label),
            "bytes": None, "path": [str(root / folder / f) for f in df.Images]}))
    out = pd.concat(parts, ignore_index=True).dropna(subset=["text"])
    train = out[out.split == "train"]
    val_idx = train.sample(frac=val_fraction, random_state=seed).index
    out.loc[val_idx, "split"] = "val"
    return out.reset_index(drop=True)


def synthetic() -> pd.DataFrame:
    labels = config.SYNTHETIC_DIR / "labels.csv"
    if not labels.exists():
        return pd.DataFrame(columns=["source", "split", "text", "bytes", "path"])
    df = pd.read_csv(labels)
    return pd.DataFrame({"source": "synthetic", "split": "synth", "text": df.text,
                         "bytes": None,
                         "path": [str(config.SYNTHETIC_DIR / "images" / f) for f in df.file]})


def load_all() -> pd.DataFrame:
    df = pd.concat([synthetic(), rxhandbd(), bd_prescription()], ignore_index=True)
    # A test word is "unseen" if no real training image has the same text (case-insensitive).
    seen = set(df[df.split == "train"].text.str.lower())
    df["unseen"] = (df.split == "test") & ~df.text.str.lower().isin(seen)
    return df
