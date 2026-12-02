"""Phase 5: synthetic handwritten medicine names for OCR pre-training.

Renders real Bangladeshi brand names in handwriting-style fonts, then roughens them so they look
like ink on a prescription pad: uneven baseline and spacing, slant, stroke width changes,
paper texture, ruled lines, blur and JPEG artefacts.

Usage:
    python -m rxreader.synth                         # 2,000 brands x 10 = 20,000 images
    python -m rxreader.synth --brands 50 --per-brand 4 --out data/synthetic_preview

Writes:
    data/synthetic/images/000000.jpg ...
    data/synthetic/labels.csv          file, text, brand, font
    eval/figures/synthetic_samples.png preview grid
"""

from __future__ import annotations

import argparse
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from . import config

STRENGTHS = ["5", "10", "20", "40", "50", "100", "250", "500", "10mg", "20mg", "500mg", "1g"]
FORMS = ["Tab", "Tab.", "Cap", "Cap.", "Syp", "Inj"]
VALID_BRAND = re.compile(r"^[A-Za-z][A-Za-z0-9\- ]{2,19}$")


# ---------------------------------------------------------------- vocabulary
def choose_brands(n: int, seed: int = 0) -> list[str]:
    """The most common brands, plus every brand in the handwriting datasets."""
    brands = pd.read_parquet(config.PROCESSED_DIR / "brands.parquet", columns=["brand", "products"])
    brands = brands[brands.brand.str.match(VALID_BRAND)]
    must: set[str] = set()
    try:
        bd = pd.read_parquet(config.BD_PRESCRIPTION_DIR / "train.parquet", columns=["medicine_name"])
        must |= set(bd.medicine_name.unique())
    except FileNotFoundError:
        pass
    rx_labels = config.RXHANDBD_DIR / "RxHandBD-ML" / "Train_Label.csv"
    if rx_labels.exists():
        rx = set(pd.read_csv(rx_labels).Text.astype(str).str.strip().str.lower())
        must |= set(brands.brand[brands.brand.str.lower().isin(rx)])
    rest = brands[~brands.brand.isin(must)].sort_values("products", ascending=False).brand
    chosen = sorted(must) + rest.head(max(0, n - len(must))).tolist()
    return chosen[:max(n, len(must))]


def surface_text(brand: str, rng: random.Random) -> str:
    """How a doctor might write it: case varies, sometimes with a dose or a form."""
    r = rng.random()
    text = brand if r < 0.6 else brand.lower() if r < 0.8 else brand.upper() if r < 0.9 else brand.capitalize()
    r = rng.random()
    if r < 0.15:
        text = f"{text} {rng.choice(STRENGTHS)}"
    elif r < 0.22:
        text = f"{rng.choice(FORMS)} {text}"
    return text


# ---------------------------------------------------------------- rendering
@dataclass
class Style:
    size: int
    ink: int
    jitter: bool
    slant: float
    squeeze: float
    rotate: float
    stroke: int  # -1 thinner, 0 none, 1 thicker


def random_style(rng: random.Random) -> Style:
    return Style(
        size=rng.randint(34, 58),
        ink=rng.randint(15, 90),
        jitter=rng.random() < 0.55,
        slant=rng.uniform(-0.12, 0.35),
        squeeze=rng.uniform(0.75, 1.15),
        rotate=rng.uniform(-4, 4),
        stroke=rng.choices([-1, 0, 1], weights=[0.15, 0.55, 0.3])[0],
    )


def draw_text(text: str, font: ImageFont.FreeTypeFont, style: Style, rng: random.Random) -> Image.Image:
    """Black-on-white text mask (L mode), tightly cropped."""
    pad = style.size
    w = int(font.getlength(text) * 1.25) + 2 * pad
    h = int(style.size * 2.2) + 2 * pad
    canvas = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(canvas)
    if style.jitter:
        x, base = pad, pad + style.size * 0.3
        for ch in text:
            dy = rng.gauss(0, style.size * 0.035)
            d.text((x, base + dy), ch, font=font, fill=255)
            x += font.getlength(ch) * rng.uniform(0.92, 1.1)
    else:
        d.text((pad, pad + style.size * 0.3), text, font=font, fill=255)
    if style.stroke == 1:
        canvas = canvas.filter(ImageFilter.MaxFilter(3))
    elif style.stroke == -1 and style.size > 44:
        canvas = canvas.filter(ImageFilter.MinFilter(3))
    # slant (shear) and horizontal squeeze
    canvas = canvas.transform(
        (int(w * style.squeeze) + pad, h), Image.Transform.AFFINE,
        (1 / style.squeeze, style.slant, -style.slant * h / 2, 0, 1, 0),
        resample=Image.Resampling.BILINEAR)
    canvas = canvas.rotate(style.rotate, resample=Image.Resampling.BILINEAR, expand=True)
    box = canvas.getbbox()
    return canvas.crop(box) if box else canvas


def paper(w: int, h: int, rng: random.Random, nprng: np.random.Generator) -> np.ndarray:
    base = rng.uniform(215, 252)
    gx = np.linspace(0, rng.uniform(-18, 18), w)[None, :]
    gy = np.linspace(0, rng.uniform(-12, 12), h)[:, None]
    bg = base + gx + gy + nprng.normal(0, rng.uniform(1.5, 7), (h, w))
    if rng.random() < 0.15:  # faint ruled line
        y = rng.randint(int(h * 0.55), h - 2)
        bg[y:y + rng.randint(1, 2), :] -= rng.uniform(25, 60)
    return bg


# Hair-line script fonts: rendered larger and never thinned, or the word disappears.
THIN_FONTS = {"MrsSaintDelafield", "LaBelleAurore", "Cedarville", "Kristi", "Zeyada",
              "WaitingfortheSunrise", "ReenieBeanie", "NothingYouCouldDo"}


def render(text: str, font_path: Path, seed: int) -> Image.Image:
    rng = random.Random(seed)
    nprng = np.random.default_rng(seed)
    style = random_style(rng)
    if any(font_path.name.startswith(t) for t in THIN_FONTS):
        style.size = int(style.size * 1.35)
        style.stroke = max(style.stroke, 0)
    font = ImageFont.truetype(str(font_path), style.size)
    mask = draw_text(text, font, style, rng)
    ink = np.asarray(mask) > 128
    if ink.mean() < 0.06:  # too faint to read: thicken once
        mask = mask.filter(ImageFilter.MaxFilter(3))
    mx, my = rng.randint(4, 24), rng.randint(3, 14)
    w, h = mask.width + 2 * mx, mask.height + 2 * my
    bg = paper(w, h, rng, nprng)
    m = np.zeros((h, w), dtype=np.float32)
    m[my:my + mask.height, mx:mx + mask.width] = np.asarray(mask, dtype=np.float32) / 255
    img = bg * (1 - m) + style.ink * m
    out = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "L")
    if rng.random() < 0.4:
        out = out.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))
    if rng.random() < 0.3:  # low-resolution phone photo
        f = rng.uniform(0.45, 0.8)
        small = out.resize((max(8, int(w * f)), max(8, int(h * f))), Image.Resampling.BILINEAR)
        out = small.resize((w, h), Image.Resampling.BILINEAR)
    return out


def preview(df: pd.DataFrame, img_dir: Path, path: Path, n: int = 24) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = df.sample(min(n, len(df)), random_state=3)
    cols = 4
    rows = int(np.ceil(len(s) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12, 1.25 * rows + 0.6))
    for ax, (_, r) in zip(axes.flat, s.iterrows()):
        ax.imshow(Image.open(img_dir / r.file), cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{r.text}  ·  {Path(r.font).stem}", fontsize=8)
        ax.axis("off")
    for ax in list(axes.flat)[len(s):]:
        ax.axis("off")
    fig.suptitle("Synthetic handwritten medicine names (label · font)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--brands", type=int, default=2000)
    ap.add_argument("--per-brand", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=config.SYNTHETIC_DIR)
    args = ap.parse_args()

    fonts = sorted(config.FONTS_DIR.glob("*.ttf"))
    if not fonts:
        raise SystemExit("No fonts. Run: python data/download.py")
    brands = choose_brands(args.brands, args.seed)
    img_dir = args.out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    rows, t0, i = [], time.time(), 0
    for brand in brands:
        for font in rng.sample(fonts, k=min(args.per_brand, len(fonts))):
            text = surface_text(brand, rng)
            name = f"{i:06d}.jpg"
            render(text, font, seed=args.seed * 1_000_003 + i).save(
                img_dir / name, quality=rng.randint(45, 92))
            rows.append((name, text, brand, font.name))
            i += 1
        if len(rows) % 2000 < args.per_brand:
            print(f"  {len(rows):,} images  {time.time() - t0:.0f}s", flush=True)

    df = pd.DataFrame(rows, columns=["file", "text", "brand", "font"])
    df.to_csv(args.out / "labels.csv", index=False)
    fig_dir = config.EVAL_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    if args.out == config.SYNTHETIC_DIR:
        preview(df, img_dir, fig_dir / "synthetic_samples.png")
    size_mb = sum(p.stat().st_size for p in img_dir.glob("*.jpg")) / 1e6
    print(f"done: {len(df):,} images, {df.brand.nunique():,} brands, {len(fonts)} fonts, "
          f"{size_mb:.0f} MB, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
