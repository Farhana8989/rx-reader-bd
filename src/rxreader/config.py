"""Project paths and shared settings, kept in one place."""

import os
from pathlib import Path

# Project root holding data/, models/ and eval/. Set RX_HOME when the package is pip-installed
# (for example in a Hugging Face Space) so data lives next to the app, not in site-packages.
ROOT = Path(os.environ.get("RX_HOME") or Path(__file__).resolve().parents[2])

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SYNTHETIC_DIR = DATA_DIR / "synthetic"
MODELS_DIR = ROOT / "models"
FONTS_DIR = DATA_DIR / "fonts"
EVAL_DIR = ROOT / "eval"

# Raw dataset folders (see data/README.md)
BD_PRESCRIPTION_DIR = RAW_DIR / "bd_prescription"
RXHANDBD_DIR = RAW_DIR / "rxhandbd"
BILINGUAL_PAGES_DIR = RAW_DIR / "bilingual_pages"
MEDICINE_BD_DIR = RAW_DIR / "medicine_bd"
DDINTER_DIR = RAW_DIR / "ddinter"

# Processed outputs
DRUGS_TABLE = PROCESSED_DIR / "drugs.parquet"

# Model names
BASELINE_MODEL = "efficientnet_b0"
OCR_MODEL = "microsoft/trocr-base-handwritten"
OCR_MODEL_SMALL = "microsoft/trocr-small-handwritten"
VLM_FALLBACK_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"

# Pipeline settings (tuned in Phases 7 and 8)
TOP_K = 5
CONFIDENCE_THRESHOLD = 0.85
