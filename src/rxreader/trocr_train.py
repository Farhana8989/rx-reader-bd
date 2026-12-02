"""Phase 6: fine-tune TrOCR on synthetic + real handwritten medicine names.

Usage (GPU):
    python -m rxreader.trocr_train --tag synth_real                 # main run
    python -m rxreader.trocr_train --tag real_only --no-synth       # ablation: no synthetic data
    python -m rxreader.trocr_train --tag zero_shot --eval-only      # base model, no training
Smoke test (CPU):
    python -m rxreader.trocr_train --model small --tag smoke --limit 48 --synth-epochs 1 --real-epochs 1

Writes:
    models/trocr-rx[-<tag>]/                        best checkpoint (git-ignored)
    eval/results/trocr_<tag>.json                   metrics
    eval/results/trocr_<tag>_test_predictions.csv   top-5 readings per test image (Phases 7-8)
    eval/results/trocr_<tag>_val_predictions.csv    same for validation (Phase 8 calibration)
    eval/results/trocr_<tag>_history.csv            per-epoch validation CER
"""

from __future__ import annotations

import argparse
import os
import io
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from . import config
from .metrics import cer, topk_accuracy, word_accuracy
from .ocr_data import load_all
from .recognize import Recognizer, to_rgb

MODELS = {"base": config.OCR_MODEL, "small": config.OCR_MODEL_SMALL}
MAX_LEN = 24


def open_image(row) -> Image.Image:
    if isinstance(row.bytes, (bytes, bytearray)):
        return to_rgb(Image.open(io.BytesIO(row.bytes)))
    return to_rgb(Image.open(row.path))


def build_dataset(torch, df: pd.DataFrame, processor, train: bool):
    from torchvision.transforms import v2 as T

    aug = T.Compose([
        T.RandomApply([T.RandomAffine(degrees=3, translate=(0.03, 0.06), scale=(0.92, 1.05),
                                      shear=(-6, 6), fill=255)], p=0.7),
        T.RandomApply([T.ColorJitter(brightness=0.2, contrast=0.25)], p=0.5),
    ]) if train else None
    tok = processor.tokenizer

    class Words(torch.utils.data.Dataset):
        def __init__(self):
            self.rows = list(df.itertuples(index=False))

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, i):
            r = self.rows[i]
            img = open_image(r)
            if aug is not None:
                img = aug(img)
            pix = processor(images=img, return_tensors="pt").pixel_values[0]
            ids = tok(r.text, max_length=MAX_LEN, truncation=True, padding="max_length").input_ids
            labels = torch.tensor([t if t != tok.pad_token_id else -100 for t in ids])
            return pix, labels

    return Words()


def train_stage(torch, model, ds, args, epochs: int, lr: float, val_eval, label: str, hist: list):
    if epochs <= 0 or len(ds) == 0:
        return
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=True,
                                     num_workers=args.workers, pin_memory=args.cuda)
    steps = epochs * math.ceil(len(dl) / args.accum)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    from transformers import get_linear_schedule_with_warmup
    sched = get_linear_schedule_with_warmup(opt, int(0.08 * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=args.cuda)
    for epoch in range(1, epochs + 1):
        model.train()
        t0, loss_sum, n = time.time(), 0.0, 0
        for step, (pix, labels) in enumerate(dl, 1):
            pix, labels = pix.to(args.device), labels.to(args.device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=args.cuda):
                loss = model(pixel_values=pix, labels=labels).loss / args.accum
            scaler.scale(loss).backward()
            if step % args.accum == 0 or step == len(dl):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
            loss_sum += loss.item() * args.accum
            n += 1
        val_cer = val_eval()
        hist.append({"stage": label, "epoch": epoch, "train_loss": loss_sum / max(n, 1),
                     "val_cer": val_cer, "minutes": (time.time() - t0) / 60})
        print(f"[{label}] epoch {epoch}/{epochs}  loss {loss_sum / max(n, 1):.3f}  "
              f"val CER {val_cer:.3f}  {(time.time() - t0) / 60:.1f} min", flush=True)


def evaluate(rec: Recognizer, df: pd.DataFrame, batch: int) -> tuple[dict, pd.DataFrame]:
    rows = []
    for i in range(0, len(df), batch):
        part = df.iloc[i:i + batch]
        guesses = rec.recognize_batch([open_image(r) for r in part.itertuples(index=False)])
        for r, g in zip(part.itertuples(index=False), guesses):
            rows.append({"source": r.source, "text": r.text, "unseen": bool(r.unseen),
                         "path": r.path,
                         **{f"guess{j + 1}": (g[j].text if j < len(g) else "") for j in range(5)},
                         **{f"prob{j + 1}": (g[j].prob if j < len(g) else 0.0) for j in range(5)},
                         **{f"conf{j + 1}": (g[j].conf if j < len(g) else 0.0) for j in range(5)}})
    pred = pd.DataFrame(rows)

    def block(p):
        top = [[r[f"guess{j}"] for j in range(1, 6) if r[f"guess{j}"]] for _, r in p.iterrows()]
        return {"images": int(len(p)), "cer": round(cer(p.guess1, p.text), 4),
                "word_accuracy": round(word_accuracy(p.guess1, p.text), 4),
                "top5_accuracy": round(topk_accuracy(top, p.text), 4)}

    metrics = {"all": block(pred)}
    for src in sorted(pred.source.unique()):
        metrics[src] = block(pred[pred.source == src])
    rx = pred[pred.source == "rxhandbd"]
    if len(rx):
        metrics["rxhandbd_unseen_words"] = block(rx[rx.unseen])
        metrics["rxhandbd_seen_words"] = block(rx[~rx.unseen])
    return metrics, pred


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="base", help="base, small, or a model id / local path")
    ap.add_argument("--tag", default="synth_real")
    ap.add_argument("--no-synth", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--synth-epochs", type=int, default=1)
    ap.add_argument("--real-epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--workers", type=int, default=0 if os.name == "nt" else 2)
    ap.add_argument("--limit", type=int, default=0, help="cap rows per split (smoke tests)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import torch
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    args.cuda = torch.cuda.is_available()
    args.device = "cuda" if args.cuda else "cpu"
    model_id = MODELS.get(args.model, args.model)
    out_dir = config.MODELS_DIR / ("trocr-rx" if args.tag == "synth_real" else f"trocr-rx-{args.tag}")
    t_start = time.time()

    df = load_all()
    if args.limit:
        df = pd.concat([g.sample(min(len(g), args.limit), random_state=args.seed)
                        for _, g in df.groupby("split")], ignore_index=True)
    split = {s: df[df.split == s].reset_index(drop=True) for s in ["synth", "train", "val", "test"]}
    print({s: len(d) for s, d in split.items()}, "| device:", args.device, "| model:", model_id)

    processor = TrOCRProcessor.from_pretrained(model_id)
    model = VisionEncoderDecoderModel.from_pretrained(model_id)
    tok = processor.tokenizer
    model.config.decoder_start_token_id = tok.cls_token_id
    model.config.pad_token_id = tok.pad_token_id
    model.config.eos_token_id = tok.sep_token_id
    model.generation_config.decoder_start_token_id = tok.cls_token_id
    model.generation_config.pad_token_id = tok.pad_token_id
    model.generation_config.eos_token_id = tok.sep_token_id
    model.to(args.device)

    hist: list[dict] = []
    if not args.eval_only:
        val_df = split["val"]
        best = {"cer": float("inf")}

        def val_eval() -> float:
            model.eval()
            rec = Recognizer.__new__(Recognizer)
            rec.torch, rec.device, rec.processor, rec.model = torch, args.device, processor, model
            rec.max_new_tokens = MAX_LEN
            preds = []
            for i in range(0, len(val_df), args.batch * 2):
                part = val_df.iloc[i:i + args.batch * 2]
                preds += rec.greedy([open_image(r) for r in part.itertuples(index=False)])
            c = cer(preds, val_df.text)
            if c < best["cer"]:
                best["cer"] = c
                model.save_pretrained(out_dir)
                processor.save_pretrained(out_dir)
            return c

        if not args.no_synth:
            train_stage(torch, model, build_dataset(torch, split["synth"], processor, True), args,
                        args.synth_epochs, args.lr * 2, val_eval, "synthetic", hist)
        train_stage(torch, model, build_dataset(torch, split["train"], processor, True), args,
                    args.real_epochs, args.lr, val_eval, "real", hist)
        rec = Recognizer(out_dir, device=args.device)
    else:
        rec = Recognizer(model_id, device=args.device)

    metrics, pred = evaluate(rec, split["test"], batch=args.batch)
    metrics.update({"tag": args.tag, "model": model_id, "synthetic_pretraining": not args.no_synth
                    and not args.eval_only, "trained": not args.eval_only, "device": args.device,
                    "train_images": {"synthetic": 0 if args.no_synth else len(split["synth"]),
                                     "real": len(split["train"])},
                    "minutes": round((time.time() - t_start) / 60, 1)})
    res = config.EVAL_DIR / "results"
    res.mkdir(parents=True, exist_ok=True)
    (res / f"trocr_{args.tag}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pred.to_csv(res / f"trocr_{args.tag}_test_predictions.csv", index=False)
    # validation predictions: Phase 8 fits its confidence calibration on these, never on test
    _, val_pred = evaluate(rec, split["val"], batch=args.batch)
    val_pred.to_csv(res / f"trocr_{args.tag}_val_predictions.csv", index=False)
    if hist:
        pd.DataFrame(hist).to_csv(res / f"trocr_{args.tag}_history.csv", index=False)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
