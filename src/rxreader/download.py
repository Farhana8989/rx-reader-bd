"""Download the public datasets into data/raw/ (Phase 2).

Usage:
    python data/download.py                      # everything (training + app)
    python -m rxreader.download --only drugs ddinter   # just what the app needs

Downloads:
  - Doctor's Handwritten Prescription BD (Parquet mirror on Hugging Face)
  - RxHandBD (Mendeley Data, checksum-verified)
  - Medicine-Dataset-of-Bangladesh (Hugging Face)
  - DDInter drug-drug interactions (one CSV per ATC group)
"""

from __future__ import annotations

import hashlib
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

from . import config

HF = "https://huggingface.co"
BD_PARQUET = HF + "/api/datasets/lance-format/handwriting-ocr/parquet/default/{split}/0.parquet"
MEDICINE_FILES = ["medicine", "generic", "indication", "manufacturer", "drug class", "dosage form"]
MEDICINE_URL = HF + "/datasets/ArnobBot/Medicine-Dataset-of-Bangladesh/resolve/main/{name}.csv"
RXHANDBD_URL = (
    "https://data.mendeley.com/public-files/datasets/dsb5r6vskg/files/"
    "98acd360-ba4c-45d0-b614-5d66f4deee47/file_downloaded"
)
RXHANDBD_SHA256 = "c6371c0a3a89301c0b6b2eac1d2d49f6f3d8e559a7a71b338655dde0a6a63b51"
DDINTER_URL = "https://ddinter.scbdd.com/static/media/download/ddinter_downloads_code_{code}.csv"
# One file per ATC group. The download page links only some of them; all 14 exist.
DDINTER_CODES = ["A", "B", "C", "D", "G", "H", "J", "L", "M", "N", "P", "R", "S", "V"]

# Handwriting-style fonts from Google Fonts (OFL / Apache 2.0), for synthetic data (Phase 5).
GOOGLE_FONTS_RAW = "https://raw.githubusercontent.com/google/fonts/main/{path}"
FONT_PATHS = [
    "ofl/allura/Allura-Regular.ttf",
    "ofl/annieuseyourtelescope/AnnieUseYourTelescope-Regular.ttf",
    "ofl/architectsdaughter/ArchitectsDaughter-Regular.ttf",
    "ofl/caveat/Caveat[wght].ttf",
    "ofl/cedarvillecursive/Cedarville-Cursive.ttf",
    "ofl/coveredbyyourgrace/CoveredByYourGrace.ttf",
    "ofl/dancingscript/DancingScript[wght].ttf",
    "ofl/gloriahallelujah/GloriaHallelujah.ttf",
    "ofl/gochihand/GochiHand-Regular.ttf",
    "ofl/handlee/Handlee-Regular.ttf",
    "ofl/indieflower/IndieFlower-Regular.ttf",
    "ofl/justmeagaindownhere/JustMeAgainDownHere.ttf",
    "ofl/kalam/Kalam-Bold.ttf",
    "ofl/kalam/Kalam-Light.ttf",
    "ofl/kalam/Kalam-Regular.ttf",
    "ofl/kristi/Kristi-Regular.ttf",
    "ofl/labelleaurore/LaBelleAurore.ttf",
    "ofl/mrssaintdelafield/MrsSaintDelafield-Regular.ttf",
    "ofl/nanumpenscript/NanumPenScript-Regular.ttf",
    "ofl/nothingyoucoulddo/NothingYouCouldDo.ttf",
    "ofl/overtherainbow/OvertheRainbow.ttf",
    "ofl/patrickhand/PatrickHand-Regular.ttf",
    "ofl/reeniebeanie/ReenieBeanie.ttf",
    "ofl/shadowsintolight/ShadowsIntoLight.ttf",
    "ofl/sueellenfrancisco/SueEllenFrancisco-Regular.ttf",
    "ofl/waitingforthesunrise/WaitingfortheSunrise.ttf",
    "ofl/zeyada/Zeyada.ttf",
    "apache/comingsoon/ComingSoon-Regular.ttf",
    "apache/homemadeapple/HomemadeApple-Regular.ttf",
    "apache/justanotherhand/JustAnotherHand-Regular.ttf",
    "apache/rocksalt/RockSalt-Regular.ttf",
    "apache/satisfy/Satisfy-Regular.ttf",
    "apache/schoolbell/Schoolbell-Regular.ttf",
    "apache/yellowtail/Yellowtail-Regular.ttf",
]


def fetch(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  skip  {dest.relative_to(config.ROOT)}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  get   {dest.relative_to(config.ROOT)}")
    req = urllib.request.Request(url, headers={"User-Agent": "rx-reader-bd-downloader"})
    with urllib.request.urlopen(req, timeout=300) as r, open(dest, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    return dest


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


GROUPS = ["handwriting", "drugs", "ddinter", "rxhandbd", "fonts"]


def main(only: list[str] | None = None) -> None:
    want = set(only or GROUPS)
    if "handwriting" in want:
        print("Doctor's Handwritten Prescription BD")
    for split in (["train", "validation", "test"] if "handwriting" in want else []):
        fetch(BD_PARQUET.format(split=split), config.BD_PRESCRIPTION_DIR / f"{split}.parquet")

    if "drugs" in want:
        print("Medicine-Dataset-of-Bangladesh")
    for name in (MEDICINE_FILES if "drugs" in want else []):
        url = MEDICINE_URL.format(name=urllib.parse.quote(name))
        fetch(url, config.MEDICINE_BD_DIR / f"{name}.csv")

    if "ddinter" in want:
        print("DDInter")
    for code in (DDINTER_CODES if "ddinter" in want else []):
        fetch(DDINTER_URL.format(code=code), config.DDINTER_DIR / f"ddinter_downloads_code_{code}.csv")

    if "rxhandbd" not in want:
        pass
    elif (config.RXHANDBD_DIR / "RxHandBD-ML" / "Train_Label.csv").exists():
        print("  skip  already extracted")
    else:
        z = fetch(RXHANDBD_URL, config.RXHANDBD_DIR / "RxHandBD-ML.zip")
        if sha256(z) != RXHANDBD_SHA256:
            z.unlink()
            raise SystemExit("RxHandBD checksum mismatch; the download was removed.")
        with zipfile.ZipFile(z) as zf:
            for member in zf.namelist():
                target = (config.RXHANDBD_DIR / member).resolve()
                if not target.is_relative_to(config.RXHANDBD_DIR.resolve()):
                    raise SystemExit(f"Unsafe path in zip: {member}")
            zf.extractall(config.RXHANDBD_DIR)
        z.unlink()

    if "fonts" in want:
        print("Handwriting fonts")
    for path in (FONT_PATHS if "fonts" in want else []):
        family = path.split("/")[1]
        fetch(GOOGLE_FONTS_RAW.format(path=urllib.parse.quote(path)), config.FONTS_DIR / Path(path).name)
        lic = "LICENSE.txt" if path.startswith("apache/") else "OFL.txt"
        lic_dest = config.FONTS_DIR / "licenses" / f"{family}-{lic}"
        if not lic_dest.exists():
            try:
                fetch(GOOGLE_FONTS_RAW.format(path=f"{path.split('/')[0]}/{family}/{lic}"), lic_dest)
            except Exception as e:  # licence file name varies for a few families
                print(f"  note  no {lic} for {family}: {e}")

    print("Done. The bilingual full-page dataset is downloaded by hand (needed in Phase 9).")


def cli() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", choices=GROUPS,
                    help="download only some groups, e.g. --only drugs ddinter (for the app)")
    main(ap.parse_args().only)


if __name__ == "__main__":
    cli()
