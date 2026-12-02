"""Phase 7: how much does brand matching improve on raw OCR?

Usage:
    python -m rxreader.matcher_eval --predictions eval/results/trocr_synth_real_test_predictions.csv
    python -m rxreader.matcher_eval --simulate          # before TrOCR results exist

Only test words whose label is a real brand count towards "brand accuracy". The rest (forms,
doses, unreadable words) measure how often the matcher wrongly claims a brand.
"""

from __future__ import annotations

import argparse
import json
import random

import pandas as pd

from . import config
from .matcher import Matcher, strip_noise
from .ocr_data import load_all
from .types import OcrGuess

# Confusions typical of handwriting OCR (both directions are used).
CONFUSIONS = [("rn", "m"), ("a", "o"), ("u", "n"), ("l", "1"), ("i", "l"), ("e", "c"),
              ("t", "f"), ("cl", "d"), ("v", "u"), ("h", "b"), ("o", "0"), ("g", "q"),
              ("n", "r"), ("x", "z"), ("y", "j")]


def corrupt(word: str, rate: float, rng: random.Random) -> str:
    w = word
    for _ in range(max(1, round(len(word) * rate))):
        op = rng.random()
        if op < 0.45:
            a, b = rng.choice(CONFUSIONS)
            if rng.random() < 0.5:
                a, b = b, a
            if a in w:
                i = rng.choice([k for k in range(len(w)) if w.startswith(a, k)])
                w = w[:i] + b + w[i + len(a):]
                continue
        i = rng.randrange(max(1, len(w)))
        if op < 0.7:      # substitute
            w = w[:i] + rng.choice("abcdefghiklmnoprstuvz") + w[i + 1:]
        elif op < 0.85:   # delete
            w = w[:i] + w[i + 1:]
        else:             # insert
            w = w[:i] + rng.choice("aeilnortu") + w[i:]
    return w or word


def simulate(labels: list[str], seed: int = 0) -> pd.DataFrame:
    """Top-5 noisy readings per label: the first is usually closest, like beam search."""
    rng = random.Random(seed)
    rows = []
    for text in labels:
        rate = rng.choice([0.0, 0.0, 0.08, 0.15, 0.25, 0.35])
        guesses = [corrupt(text, rate, rng) if rate else text]
        while len(guesses) < 5:
            guesses.append(corrupt(text, rate + 0.1 * len(guesses), rng))
        probs = sorted((rng.random() for _ in range(5)), reverse=True)
        total = sum(probs)
        rows.append({"text": text, **{f"guess{i + 1}": g for i, g in enumerate(guesses)},
                     **{f"prob{i + 1}": p / total for i, p in enumerate(probs)}})
    return pd.DataFrame(rows)


def evaluate(pred: pd.DataFrame, m: Matcher) -> dict:
    keys = set(m.keys)
    pred = pred.copy()
    pred["gold"] = pred.text.map(lambda t: strip_noise(t, True))
    pred.loc[~pred.gold.isin(keys), "gold"] = pred.loc[~pred.gold.isin(keys), "text"].map(
        lambda t: strip_noise(t, False))
    pred["is_brand"] = pred.gold.isin(keys)

    raw, matched, top5, confident_right, confident_n, false_claims = [], [], [], 0, 0, 0
    for r in pred.itertuples(index=False):
        guesses = [OcrGuess(getattr(r, f"guess{i}"), float(getattr(r, f"prob{i}")))
                   for i in range(1, 6) if isinstance(getattr(r, f"guess{i}"), str)
                   and getattr(r, f"guess{i}")]
        ranked = m.rank(guesses, limit=5)
        best = m.match(guesses)
        if r.is_brand:
            raw.append(strip_noise(r.guess1, True) == r.gold or strip_noise(r.guess1) == r.gold)
            matched.append(bool(ranked) and ranked[0].key == r.gold)
            top5.append(r.gold in {c.key for c in ranked})
            if best and best.confident:
                confident_n += 1
                confident_right += ranked[0].key == r.gold
        elif best and best.confident:
            false_claims += 1

    n_brand, n_other = len(raw), int((~pred.is_brand).sum())
    return {
        "brand_words": n_brand,
        "raw_ocr_accuracy": round(sum(raw) / max(n_brand, 1), 4),
        "matched_accuracy": round(sum(matched) / max(n_brand, 1), 4),
        "matched_top5_accuracy": round(sum(top5) / max(n_brand, 1), 4),
        "confident_share": round(confident_n / max(n_brand, 1), 4),
        "accuracy_when_confident": round(confident_right / max(confident_n, 1), 4),
        "non_brand_words": n_other,
        "non_brand_wrongly_confident": round(false_claims / max(n_other, 1), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", type=str)
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    m = Matcher()
    if args.simulate:
        test = load_all()
        test = test[test.split == "test"]
        pred = simulate(test.text.tolist(), args.seed)
        tag, note = "simulated", "Simulated OCR errors on real test labels (not real TrOCR output)."
    else:
        pred = pd.read_csv(args.predictions)
        tag = "trocr"
        note = f"TrOCR top-5 predictions from `{args.predictions}`."
    res = evaluate(pred, m)
    res["input"] = note
    out = config.EVAL_DIR / "results" / f"matcher_{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
