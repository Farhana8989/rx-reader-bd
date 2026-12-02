"""Hugging Face Space entry point for Rx Reader BD."""

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("RX_HOME", str(HERE))  # data/, eval/ and models/ live next to this file

from rxreader import config  # noqa: E402
from rxreader.download import main as download  # noqa: E402

download(["drugs", "ddinter"])  # ~25 MB; skipped when already present
if not (config.PROCESSED_DIR / "brands.parquet").exists():
    from rxreader.drugdb import main as build_drug_table

    build_drug_table()

from rxreader.app import build_ui  # noqa: E402

build_ui().launch()
