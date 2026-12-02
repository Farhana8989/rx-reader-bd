"""Download the public datasets into data/raw/. See src/rxreader/download.py.

    python data/download.py
    python data/download.py --only drugs ddinter
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rxreader.download import cli  # noqa: E402

if __name__ == "__main__":
    cli()
