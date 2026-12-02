"""Stage 5: one calibrated confidence per word, and the "Not sure" rule (Phase 8).

For every word the OCR + matcher produce six signals. A logistic calibration (Platt scaling over
several features), fitted on the VALIDATION split only, maps them to P(the matched brand is
right). The accept threshold is the lowest one whose validation accuracy reaches the target
(default 97%), which maximises how many words are accepted. Everything is then reported on test.

Words that aren't brands ("tablet", doses, scribbles) count as negatives: claiming any brand for
them is wrong, so the calibration learns to distrust them.

Usage:
    python -m rxreader.confidence --tag synth_real          # TrOCR predictions from Phase 6
    python -m rxreader.confidence --simulate                # before GPU results exist

Writes:
    eval/results/confidence_<tag>.json        calibration parameters, threshold and metrics
    eval/figures/confidence_<tag>.png         reliability diagram + coverage vs accuracy
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .matcher import Matcher, strip_noise
from .types import OcrGuess

FEATURES = ["ocr_share", "ocr_conf", "match_score", "similarity", "margin", "agreement"]


def guesses_of(row) -> list[OcrGuess]:
    out = []
    for i in range(1, 6):
        t = row.get(f"guess{i}")
        if isinstance(t, str) and t:
            out.append(OcrGuess(t, float(row.get(f"prob{i}", 0.0)), float(row.get(f"conf{i}", 1.0))))
    return out


def word_features(guesses: list[OcrGuess], m: Matcher) -> tuple[dict, str | None]:
    """Signals for one word, and the matcher's top brand key (None if no candidate)."""
    ranked = m.rank(guesses, limit=2)
    if not ranked or not guesses:
        return dict.fromkeys(FEATURES, 0.0), None
    top = ranked[0]
    second = ranked[1].score if len(ranked) > 1 else 0.0
    agree = 0.0
    for g in guesses:  # share of beam probability whose own best brand is the same
        r = m.rank([OcrGuess(g.text, 1.0)], limit=1)
        if r and r[0].key == top.key:
            agree += g.prob
    return {
        "ocr_share": guesses[0].prob, "ocr_conf": guesses[0].conf, "match_score": top.score,
        "similarity": top.similarity, "margin": top.score - second, "agreement": agree,
    }, top.key


def build_table(pred: pd.DataFrame, m: Matcher) -> pd.DataFrame:
    keys = set(m.keys)
    rows = []
    for r in pred.to_dict("records"):
        feats, key = word_features(guesses_of(r), m)
        gold = strip_noise(r["text"], True)
        if gold not in keys:
            gold = strip_noise(r["text"])
        is_brand = gold in keys
        rows.append({**feats, "pred_key": key, "gold": gold, "is_brand": is_brand,
                     "correct": bool(is_brand and key == gold), "path": r.get("path"),
                     "text": r["text"]})
    return pd.DataFrame(rows)


@dataclass
class Calibrator:
    mean: np.ndarray
    std: np.ndarray
    coef: np.ndarray
    intercept: float
    threshold: float = 0.5

    def prob(self, X: np.ndarray) -> np.ndarray:
        z = ((X - self.mean) / self.std) @ self.coef + self.intercept
        return 1 / (1 + np.exp(-z))

    def to_dict(self) -> dict:
        return {"features": FEATURES, "mean": self.mean.tolist(), "std": self.std.tolist(),
                "coef": self.coef.tolist(), "intercept": self.intercept,
                "threshold": self.threshold}

    @classmethod
    def from_dict(cls, d: dict) -> Calibrator:
        return cls(np.array(d["mean"]), np.array(d["std"]), np.array(d["coef"]),
                   float(d["intercept"]), float(d["threshold"]))


def fit(table: pd.DataFrame) -> Calibrator:
    from sklearn.linear_model import LogisticRegression

    X = table[FEATURES].to_numpy(float)
    y = table.correct.to_numpy(int)
    mean, std = X.mean(0), X.std(0) + 1e-9
    lr = LogisticRegression(C=1.0, max_iter=1000).fit((X - mean) / std, y)
    return Calibrator(mean, std, lr.coef_[0], float(lr.intercept_[0]))


def choose_threshold(p: np.ndarray, correct: np.ndarray, target: float) -> float:
    """Lowest threshold whose accepted words reach the target accuracy (max coverage)."""
    order = np.argsort(-p)
    acc = np.cumsum(correct[order]) / np.arange(1, len(p) + 1)
    ok = np.where(acc >= target)[0]
    if len(ok) == 0:
        return 1.0
    return float(p[order][ok.max()])


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if mask.any():
            total += mask.mean() * abs(p[mask].mean() - y[mask].mean())
    return float(total)


def report(p: np.ndarray, y: np.ndarray, t: float) -> dict:
    acc_mask = p >= t
    return {
        "words": int(len(p)),
        "accuracy_if_all_accepted": round(float(y.mean()), 4),
        "coverage": round(float(acc_mask.mean()), 4),
        "accuracy_when_accepted": round(float(y[acc_mask].mean()) if acc_mask.any() else 0.0, 4),
        "not_sure_share": round(float((~acc_mask).mean()), 4),
        "wrong_but_accepted_share": round(float((acc_mask & (y == 0)).mean()), 4),
        "ece": round(ece(p, y), 4),
        "brier": round(float(np.mean((p - y) ** 2)), 4),
    }


def plot(p: np.ndarray, y: np.ndarray, t: float, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4))
    edges = np.linspace(0, 1, 11)
    mids, accs, counts = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if mask.sum() >= 5:
            mids.append(p[mask].mean()); accs.append(y[mask].mean()); counts.append(mask.sum())
    ax[0].plot([0, 1], [0, 1], ls="--", color="#999", lw=1, label="perfect calibration")
    ax[0].plot(mids, accs, marker="o", color="#4c72b0", label="model")
    ax[0].set_xlabel("predicted confidence"); ax[0].set_ylabel("actual accuracy")
    ax[0].set_title("Reliability diagram"); ax[0].legend(loc="upper left")
    order = np.argsort(-p)
    cov = np.arange(1, len(p) + 1) / len(p)
    acc = np.cumsum(y[order]) / np.arange(1, len(p) + 1)
    ax[1].plot(cov, acc, color="#55a868")
    c_t = (p >= t).mean()
    ax[1].axvline(c_t, ls="--", color="#c44e52", lw=1)
    ax[1].annotate(f"threshold {t:.2f}\n{c_t:.0%} of words accepted", (c_t, acc[max(int(c_t * len(p)) - 1, 0)]),
                   xytext=(10, -40), textcoords="offset points", fontsize=9, color="#c44e52")
    ax[1].set_xlabel("share of words accepted (coverage)"); ax[1].set_ylabel("accuracy of accepted words")
    ax[1].set_title("Coverage vs accuracy"); ax[1].set_ylim(max(0, acc.min() - 0.05), 1.01)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def load(tag: str = "synth_real") -> Calibrator | None:
    f = config.EVAL_DIR / "results" / f"confidence_{tag}.json"
    if not f.exists():
        return None
    return Calibrator.from_dict(json.loads(f.read_text(encoding="utf-8"))["calibrator"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="synth_real")
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--target", type=float, default=0.97)
    args = ap.parse_args()
    m = Matcher()
    res_dir = config.EVAL_DIR / "results"
    if args.simulate:
        from .matcher_eval import simulate
        from .ocr_data import load_all
        df = load_all()
        val = simulate(df[df.split == "val"].text.tolist(), seed=1)
        test = simulate(df[df.split == "test"].text.tolist(), seed=2)
        val["conf1"] = test["conf1"] = 1.0
        tag, note = "simulated", "Simulated OCR errors (not real TrOCR output)."
    else:
        val = pd.read_csv(res_dir / f"trocr_{args.tag}_val_predictions.csv", keep_default_na=False)
        test = pd.read_csv(res_dir / f"trocr_{args.tag}_test_predictions.csv", keep_default_na=False)
        tag, note = args.tag, f"TrOCR `{args.tag}` predictions; fitted on validation, reported on test."

    tv, tt = build_table(val, m), build_table(test, m)
    cal = fit(tv)
    pv = cal.prob(tv[FEATURES].to_numpy(float))
    cal.threshold = choose_threshold(pv, tv.correct.to_numpy(int), args.target)
    pt = cal.prob(tt[FEATURES].to_numpy(float))
    yt = tt.correct.to_numpy(int)
    out = {
        "input": note, "target_accuracy": args.target, "threshold": round(cal.threshold, 4),
        "validation": report(pv, tv.correct.to_numpy(int), cal.threshold),
        "test": report(pt, yt, cal.threshold),
        "test_brand_words_only": report(pt[tt.is_brand], yt[tt.is_brand], cal.threshold),
        "feature_weights": dict(zip(FEATURES, [round(float(c), 3) for c in cal.coef])),
        "calibrator": cal.to_dict(),
    }
    (res_dir / f"confidence_{tag}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    tt.assign(confidence=pt).to_csv(res_dir / f"confidence_{tag}_test.csv", index=False)
    fig_dir = config.EVAL_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot(pt, yt, cal.threshold, fig_dir / f"confidence_{tag}.png",
         f"Confidence on test ({'simulated OCR errors' if args.simulate else 'TrOCR ' + tag})")
    print(json.dumps({k: v for k, v in out.items() if k != "calibrator"}, indent=2))


if __name__ == "__main__":
    main()
