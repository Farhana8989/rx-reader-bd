"""Run every stage: photo in, medicines and warnings out (Phase 9).

    preprocess -> detect words -> read (top-5) -> match brand -> confidence
        -> [second reader for unsure words] -> interactions between confident medicines

Safety rules
  * A word below the confidence threshold is never silently guessed: it is either confirmed by the
    second reader (which may only pick one of the OCR's own candidates) or reported as "not sure".
  * Interactions are checked only between medicines the pipeline is confident about.
  * Ingredients DDInter doesn't list are reported as "interaction data unavailable", never "safe".

Usage:
    python -m rxreader.pipeline photo.jpg                       # uses models/trocr-rx if present
    python -m rxreader.pipeline photo.jpg --second-reader qwen  # or claude
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict

import numpy as np

from .confidence import FEATURES, Calibrator, load, word_features
from .detect import crop, detect_words
from .interactions import InteractionIndex
from .matcher import Matcher, strip_noise
from .preprocess import preprocess
from .types import OcrGuess, PrescriptionResult, WordResult

DISCLAIMER = ("Research demo, not medical advice. Always confirm medicines and interactions "
              "with a doctor or pharmacist.")


class Pipeline:
    def __init__(self, recognizer=None, matcher: Matcher | None = None,
                 calibrator: Calibrator | None = None, interactions: InteractionIndex | None = None,
                 second_reader=None, batch: int = 8):
        if recognizer is None:
            from .config import MODELS_DIR, OCR_MODEL
            from .recognize import Recognizer
            local = MODELS_DIR / "trocr-rx"
            recognizer = Recognizer(local if local.exists() else OCR_MODEL)
        self.recognizer = recognizer
        self.matcher = matcher or Matcher()
        self.calibrator = calibrator if calibrator is not None else load()
        self.interactions = interactions or InteractionIndex()
        self.second_reader = second_reader
        self.batch = batch

    def _confidence(self, feats: dict, guesses: list[OcrGuess]) -> tuple[float | None, bool]:
        """(calibrated confidence or None, accept?).

        Without a fitted calibrator there is no honest probability to show, so it returns None and
        falls back to the matcher's own rule (high similarity and a clear margin)."""
        if self.calibrator is not None:
            p = float(self.calibrator.prob(np.array([[feats[f] for f in FEATURES]]))[0])
            return p, p >= self.calibrator.threshold
        best = self.matcher.match(guesses)
        return None, bool(best and best.confident)

    def read(self, image) -> PrescriptionResult:
        gray = preprocess(image)
        self.last_image = gray  # the cleaned, deskewed page the boxes refer to
        boxes = detect_words(gray)
        crops = [crop(gray, b) for b in boxes]
        guesses_all: list[list[OcrGuess]] = []
        for i in range(0, len(crops), self.batch):
            guesses_all += self.recognizer.recognize_batch(crops[i:i + self.batch])

        result = PrescriptionResult()
        for box, img, guesses in zip(boxes, crops, guesses_all):
            feats, key = word_features(guesses, self.matcher)
            # the most likely reading is only a form or dose ("tablet", "500mg"): not a medicine
            if key is None or not strip_noise(guesses[0].text):
                result.words.append(WordResult(box, guesses, "not_a_medicine"))
                continue
            ranked = self.matcher.rank(guesses, limit=5)
            conf, ok = self._confidence(feats, guesses)
            status = "accepted" if ok else "not_sure"
            if not ok and self.second_reader is not None:
                from .fallback import resolve
                vlm = self.second_reader.read(img, [c.brand for c in ranked])
                new_key, status = resolve(guesses, vlm, self.matcher)
                if new_key:
                    key = new_key
            if status == "not_sure":
                result.words.append(WordResult(box, guesses, status, confidence=conf,
                                               candidates=[c.brand for c in ranked[:3]]))
                continue
            row = self.matcher.table.loc[key]
            result.words.append(WordResult(box, guesses, status, brand=row.brand,
                                           generic=row.generic, ingredients=list(row.ingredients),
                                           confidence=conf))

        ingredients = list(dict.fromkeys(i for w in result.medicines for i in w.ingredients))
        result.interactions, result.interaction_data_unavailable = self.interactions.check(ingredients)
        return result


def format_result(r: PrescriptionResult) -> str:
    lines = ["MEDICINES"]
    for w in r.medicines:
        tag = {"verified": " (checked by second reader)",
               "corrected": " (corrected by second reader)"}.get(w.status, "")
        conf = f"  [{w.confidence:.0%} sure]" if w.confidence is not None else ""
        lines.append(f"  {w.brand:<18} {w.generic}{conf}{tag}")
    if r.uncertain_words:
        lines.append("NOT SURE (please confirm with a pharmacist)")
        for w in r.uncertain_words:
            lines.append(f"  read as '{w.guesses[0].text}'; could be: {', '.join(w.candidates)}")
    lines.append("INTERACTIONS")
    if r.interactions:
        for i in r.interactions:
            level = "LISTED (severity unknown)" if i.level == "Unknown" else i.level.upper()
            lines.append(f"  {level:<9} {i.drug_a} + {i.drug_b}")
    else:
        lines.append("  none found among the confident medicines")
    if r.interaction_data_unavailable:
        lines.append("  interaction data unavailable for: " + ", ".join(r.interaction_data_unavailable))
    lines.append(DISCLAIMER)
    return "\n".join(lines)


def main() -> None:
    from PIL import Image

    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--model", help="TrOCR checkpoint (default: models/trocr-rx or the base model)")
    ap.add_argument("--second-reader", choices=["none", "qwen", "claude"], default="none")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    rec = None
    if args.model:
        from .recognize import Recognizer
        rec = Recognizer(args.model)
    reader = None
    if args.second_reader == "qwen":
        from .fallback import QwenReader
        reader = QwenReader()
    elif args.second_reader == "claude":
        from .fallback import ClaudeReader
        reader = ClaudeReader()
    result = Pipeline(recognizer=rec, second_reader=reader).read(Image.open(args.image).convert("RGB"))
    if args.json:
        print(json.dumps(asdict(result), indent=2, default=str))
    else:
        print(format_result(result))


if __name__ == "__main__":
    main()
