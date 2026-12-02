"""Phase 4: closed-set baseline. EfficientNet-B0 classifies a word crop into one of 78 brands.

Usage:
    python -m rxreader.baseline                 # train + evaluate (CPU or GPU, auto)
    python -m rxreader.baseline --epochs 2      # quick smoke run

Writes:
    models/baseline_effnet_b0.pt          best checkpoint (git-ignored)
    eval/results/baseline_metrics.json    numbers for the README table
    eval/reports/baseline.md              short report
    eval/figures/baseline_curves.png      loss / accuracy per epoch
    eval/figures/baseline_confusions.png  most-confused brand pairs
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from . import config

H, W = 64, 256  # word crops are wide and short: median 155 x 53 px


# ---------------------------------------------------------------- data
def load_split(split: str) -> pd.DataFrame:
    df = pd.read_parquet(config.BD_PRESCRIPTION_DIR / f"{split}.parquet",
                         columns=["image", "medicine_name", "generic_name"])
    df["image"] = df.image.map(lambda x: x["bytes"] if isinstance(x, dict) else x)
    return df


def to_canvas(png: bytes, h: int = H, w: int = W) -> np.ndarray:
    """Grayscale, flatten transparency onto white, fit inside h x w keeping aspect, pad white."""
    im = Image.open(io.BytesIO(png))
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    im = im.convert("L")
    im = ImageOps.contain(im, (w, h), Image.Resampling.BILINEAR)
    canvas = Image.new("L", (w, h), 255)
    canvas.paste(im, ((w - im.width) // 2, (h - im.height) // 2))
    return np.asarray(canvas, dtype=np.uint8)


def prepare(df: pd.DataFrame, classes: list[str]) -> tuple[np.ndarray, np.ndarray]:
    idx = {c: i for i, c in enumerate(classes)}
    x = np.stack([to_canvas(b) for b in df.image])
    y = df.medicine_name.map(idx).to_numpy()
    return x, y


# ---------------------------------------------------------------- training
def build(args):
    import timm
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset
    from torchvision.transforms import v2 as T

    class Crops(Dataset):
        def __init__(self, x, y, train):
            self.x, self.y = torch.from_numpy(x), torch.from_numpy(y)
            aug = [
                T.RandomAffine(degrees=4, translate=(0.04, 0.08), scale=(0.9, 1.08),
                               shear=(-8, 8), fill=1.0),
                T.RandomApply([T.GaussianBlur(3, sigma=(0.1, 1.0))], p=0.3),
                T.ColorJitter(brightness=0.25, contrast=0.3),
            ] if train else []
            self.tf = T.Compose([*aug, T.Normalize([0.5], [0.5])])

        def __len__(self):
            return len(self.y)

        def __getitem__(self, i):
            img = self.x[i].float().div(255).unsqueeze(0)  # 1 x H x W
            return self.tf(img), self.y[i]

    def loader(x, y, train):
        return DataLoader(Crops(x, y, train), batch_size=args.batch, shuffle=train,
                          num_workers=0, drop_last=False)

    model = timm.create_model("efficientnet_b0", pretrained=not args.scratch,
                              num_classes=args.num_classes, in_chans=1, drop_rate=0.2)
    return torch, nn, model, loader


def run_epoch(torch, model, dl, loss_fn, device, opt=None, sched=None):
    train = opt is not None
    model.train(train)
    total, correct, loss_sum = 0, 0, 0.0
    with torch.set_grad_enabled(train):
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb)
            loss = loss_fn(out, yb)
            if train:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
            loss_sum += loss.item() * len(yb)
            correct += (out.argmax(1) == yb).sum().item()
            total += len(yb)
    return loss_sum / total, correct / total


def predict(torch, model, dl, device):
    model.eval()
    logits, ys = [], []
    with torch.no_grad():
        for xb, yb in dl:
            logits.append(model(xb.to(device)).float().cpu())
            ys.append(yb)
    return torch.cat(logits).numpy(), torch.cat(ys).numpy()


# ---------------------------------------------------------------- reporting
def save_curves(hist: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h = pd.DataFrame(hist)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(h.epoch, h.train_loss, label="train"); ax[0].plot(h.epoch, h.val_loss, label="validation")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(h.epoch, h.train_acc, label="train"); ax[1].plot(h.epoch, h.val_acc, label="validation")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("epoch"); ax[1].set_ylim(0, 1); ax[1].legend()
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def confused_pairs(y, pred, classes, k=12) -> pd.DataFrame:
    rows = [(classes[t], classes[p]) for t, p in zip(y, pred) if t != p]
    if not rows:
        return pd.DataFrame(columns=["true", "predicted", "count"])
    df = pd.DataFrame(rows, columns=["true", "predicted"])
    return df.value_counts().reset_index(name="count").head(k)


def save_confusions(pairs: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if pairs.empty:
        return
    p = pairs.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(p) + 1))
    ax.barh([f"{t} → {q}" for t, q in zip(p.true, p.predicted)], p["count"], color="#c44e52")
    ax.set_xlabel("test images"); ax.set_title("Most common mistakes (true → predicted)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--scratch", action="store_true", help="no ImageNet weights")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed)
    t0 = time.time()
    train_df, val_df, test_df = (load_split(s) for s in ("train", "validation", "test"))
    classes = sorted(train_df.medicine_name.unique())
    args.num_classes = len(classes)
    brand_to_generic = dict(zip(train_df.medicine_name, train_df.generic_name))
    xtr, ytr = prepare(train_df, classes)
    xva, yva = prepare(val_df, classes)
    xte, yte = prepare(test_df, classes)
    print(f"data ready: {len(ytr)} train / {len(yva)} val / {len(yte)} test, "
          f"{len(classes)} classes, {time.time() - t0:.0f}s")

    torch, nn, model, loader = build(args)
    torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        torch.set_num_threads(os.cpu_count() or 4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    dl_tr, dl_va, dl_te = loader(xtr, ytr, True), loader(xva, yva, False), loader(xte, yte, False)

    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(dl_tr),
                                                pct_start=0.15)

    config.MODELS_DIR.mkdir(exist_ok=True)
    ckpt = config.MODELS_DIR / "baseline_effnet_b0.pt"
    best, best_epoch, wait, hist = -1.0, 0, 0, []
    for epoch in range(1, args.epochs + 1):
        te = time.time()
        tr_loss, tr_acc = run_epoch(torch, model, dl_tr, loss_fn, device, opt, sched)
        va_loss, va_acc = run_epoch(torch, model, dl_va, loss_fn, device)
        hist.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc, val_loss=va_loss, val_acc=va_acc))
        print(f"epoch {epoch:2d}  train {tr_loss:.3f}/{tr_acc:.3f}  val {va_loss:.3f}/{va_acc:.3f}  "
              f"{time.time() - te:.0f}s", flush=True)
        if va_acc > best:
            best, best_epoch, wait = va_acc, epoch, 0
            torch.save({"model": model.state_dict(), "classes": classes, "h": H, "w": W}, ckpt)
        else:
            wait += 1
            if wait >= args.patience:
                print(f"early stop: no val improvement for {args.patience} epochs")
                break

    model.load_state_dict(torch.load(ckpt, map_location=device)["model"])
    logits, y = predict(torch, model, dl_te, device)
    pred = logits.argmax(1)
    top5 = np.argsort(-logits, 1)[:, :5]

    from sklearn.metrics import f1_score
    acc = float((pred == y).mean())
    top5_acc = float(np.mean([t in row for t, row in zip(y, top5)]))
    macro_f1 = float(f1_score(y, pred, average="macro"))
    gen_acc = float(np.mean([brand_to_generic[classes[p]] == brand_to_generic[classes[t]]
                             for p, t in zip(pred, y)]))
    per_class = pd.Series(pred == y).groupby(y).mean()
    worst = [(classes[i], float(a)) for i, a in per_class.sort_values().head(8).items()]

    pairs = confused_pairs(y, pred, classes)
    out_fig = config.EVAL_DIR / "figures"; out_fig.mkdir(parents=True, exist_ok=True)
    save_curves(hist, out_fig / "baseline_curves.png")
    save_confusions(pairs, out_fig / "baseline_confusions.png")

    metrics = {
        "model": "efficientnet_b0", "pretrained": not args.scratch, "input": f"{H}x{W} grayscale",
        "device": device, "epochs_run": len(hist), "best_epoch": best_epoch,
        "val_accuracy": round(best, 4), "test_accuracy": round(acc, 4),
        "test_top5_accuracy": round(top5_acc, 4), "test_macro_f1": round(macro_f1, 4),
        "test_generic_accuracy": round(gen_acc, 4), "test_images": int(len(y)),
        "worst_classes": worst, "train_minutes": round((time.time() - t0) / 60, 1),
    }
    res = config.EVAL_DIR / "results"; res.mkdir(parents=True, exist_ok=True)
    (res / "baseline_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (res / "baseline_history.csv").write_text(pd.DataFrame(hist).to_csv(index=False), encoding="utf-8")

    rep = config.EVAL_DIR / "reports"; rep.mkdir(parents=True, exist_ok=True)
    pair_rows = "\n".join(f"| {r.true} | {r.predicted} | {r['count']} |" for _, r in pairs.iterrows())
    worst_rows = "\n".join(f"| {c} | {a:.0%} |" for c, a in worst)
    (rep / "baseline.md").write_text(f"""# Baseline: EfficientNet-B0 on 78 brand classes (Phase 4)

Generated by `python -m rxreader.baseline`.

| Metric (test, {len(y)} images) | Value |
| --- | --- |
| Top-1 accuracy | **{acc:.1%}** |
| Top-5 accuracy | {top5_acc:.1%} |
| Macro F1 | {macro_f1:.3f} |
| Generic-name accuracy (right generic, even if wrong brand) | {gen_acc:.1%} |
| Best validation accuracy | {best:.1%} (epoch {best_epoch}) |

Setup: ImageNet-pretrained EfficientNet-B0 (timm), 1-channel {H}x{W} input (aspect kept, white padding),
affine + blur + contrast augmentation, AdamW with one-cycle LR, label smoothing 0.1, early stopping on
validation accuracy. Trained on {device.upper()} in {metrics['train_minutes']} minutes.

![Training curves](../figures/baseline_curves.png)

## Hardest classes

| Brand | Test accuracy |
| --- | --- |
{worst_rows}

## Most common mistakes

| True brand | Predicted | Test images |
| --- | --- | --- |
{pair_rows}

![Most confused pairs](../figures/baseline_confusions.png)

## Limitation

This model can only answer with one of the 78 brands it was trained on. On RxHandBD, 262 of 449
test words never appear in training, so a closed-set classifier can't read them at all. That is
the gap the open-vocabulary TrOCR model (Phase 6) and drug matcher (Phase 7) close.
""", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
