"""Phase 10: test the whole pipeline on real prescription photos.

Put photos and a labels file in eval/realworld/ (git-ignored, see its README):

    eval/realworld/photos/rx01.jpg ...
    eval/realworld/labels.csv        file,medicines
                                     rx01.jpg,Napa;Seclo;Rivotril

Usage:
    python -m rxreader.realworld
    python -m rxreader.realworld --publish-failures   # also save 5 annotated failure examples
                                                      # (ONLY for photos that are already blurred)

Medicine-level scores per photo, then summed:
    precision  medicines the app reported (with confidence) that are really on the prescription
    recall     medicines on the prescription that the app reported with confidence
    not sure   words the app flagged instead of guessing
    wrong      reported medicines that are NOT on the prescription (the dangerous error)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from PIL import Image

from . import config
from .matcher import strip_noise

ROOT = config.EVAL_DIR / "realworld"


def key(name: str) -> str:
    return strip_noise(name, keep_suffixes=True)


def evaluate(labels: pd.DataFrame, photo_dir: Path, pipeline) -> tuple[pd.DataFrame, dict, list]:
    """Score the pipeline on labelled photos. Returns per-photo rows, a summary and failures."""
    rows, fails = [], []
    for r in labels.itertuples():
        truth = {key(m) for m in str(r.medicines).split(";") if m.strip()}
        img = Image.open(photo_dir / r.file).convert("RGB")
        res = pipeline.read(img)
        got = {key(w.brand) for w in res.medicines}
        right, wrong, missed = got & truth, got - truth, truth - got
        rows.append({"file": r.file, "truth": len(truth), "reported": len(got),
                     "right": len(right), "wrong": len(wrong), "missed": len(missed),
                     "not_sure": len(res.uncertain_words),
                     "wrong_names": ";".join(sorted(wrong)), "missed_names": ";".join(sorted(missed))})
        if wrong or missed:
            fails.append((len(wrong) * 3 + len(missed), r.file, pipeline.last_image, res))
    df = pd.DataFrame(rows)
    tot = df.sum(numeric_only=True)
    summary = {
        "photos": int(len(df)),
        "medicines_on_prescriptions": int(tot.truth),
        "precision": round(float(tot.right / max(tot.reported, 1)), 4),
        "recall": round(float(tot.right / max(tot.truth, 1)), 4),
        "wrong_medicines_reported": int(tot.wrong),
        "not_sure_words": int(tot.not_sure),
        "photos_fully_correct": int(((df.wrong == 0) & (df.missed == 0)).sum()),
    }
    return df, summary, fails


def main() -> None:
    from .app import annotate
    from .pipeline import Pipeline

    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=ROOT)
    ap.add_argument("--publish-failures", action="store_true")
    args = ap.parse_args()
    root = args.dir
    df, summary, fails = evaluate(pd.read_csv(root / "labels.csv"), root / "photos", Pipeline())
    res_dir = config.EVAL_DIR / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "realworld.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    df.to_csv(root / "results.csv", index=False)  # stays local (git-ignored)

    lines = ["# Real-world test (Phase 10)", "", "| Measure | Value |", "| --- | --- |"]
    lines += [f"| {k.replace('_', ' ').capitalize()} | {v:.1%} |" if isinstance(v, float)
              else f"| {k.replace('_', ' ').capitalize()} | {v} |" for k, v in summary.items()]
    lines += ["", "## Where it fails", ""]
    if args.publish_failures and fails:
        out = config.EVAL_DIR / "figures" / "failures"
        out.mkdir(parents=True, exist_ok=True)
        for n, (_, f, gray, res) in enumerate(sorted(fails, key=lambda x: -x[0])[:5], 1):
            annotate(gray, res).save(out / f"failure_{n}.jpg", quality=85)
            row = df[df.file == f].iloc[0]
            lines += [f"### Example {n}", f"![failure {n}](../figures/failures/failure_{n}.jpg)", "",
                      f"- Wrongly reported: {row.wrong_names or 'none'}",
                      f"- Missed: {row.missed_names or 'none'}", "- Why: _write the reason here_", ""]
    else:
        lines += ["Run with `--publish-failures` (blurred photos only) to add annotated examples."]
    (config.EVAL_DIR / "reports").mkdir(parents=True, exist_ok=True)
    (config.EVAL_DIR / "reports" / "realworld.md").write_text("\n".join(lines) + "\n",
                                                              encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
