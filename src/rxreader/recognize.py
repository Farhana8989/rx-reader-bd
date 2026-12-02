"""Stage 3: read word crops with (fine-tuned) TrOCR (Phase 6).

    rec = Recognizer("models/trocr-rx")        # or a Hugging Face model id
    guesses = rec.recognize(pil_image)         # top-5 OcrGuess, most likely first

Each guess carries two numbers:
  prob   share of probability among the k beams (sums to 1): "which reading is it?"
  conf   geometric-mean token probability of that reading (0-1): "how sure overall?"
Phase 8 calibrates these into a single confidence.
"""

from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np
from PIL import Image

from .config import OCR_MODEL, TOP_K
from .types import OcrGuess


def to_rgb(img) -> Image.Image:
    """Accept PIL, numpy (gray/RGB) or PNG/JPEG bytes; flatten transparency onto white."""
    if isinstance(img, (bytes, bytearray)):
        img = Image.open(io.BytesIO(img))
    elif isinstance(img, np.ndarray):
        img = Image.fromarray(img)
    elif isinstance(img, (str, Path)):
        img = Image.open(img)
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
    return img.convert("RGB")


class Recognizer:
    def __init__(self, model: str | Path = OCR_MODEL, device: str | None = None,
                 num_beams: int = TOP_K, max_new_tokens: int = 24):
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = TrOCRProcessor.from_pretrained(str(model))
        self.model = VisionEncoderDecoderModel.from_pretrained(str(model)).to(self.device).eval()
        self.num_beams = num_beams
        self.max_new_tokens = max_new_tokens

    def recognize_batch(self, images, top_k: int = TOP_K) -> list[list[OcrGuess]]:
        torch = self.torch
        k = min(top_k, self.num_beams)
        pix = self.processor(images=[to_rgb(i) for i in images], return_tensors="pt").pixel_values
        with torch.no_grad():
            out = self.model.generate(
                pix.to(self.device), num_beams=self.num_beams, num_return_sequences=k,
                max_new_tokens=self.max_new_tokens, early_stopping=True,
                output_scores=True, return_dict_in_generate=True, length_penalty=1.0)
        texts = self.processor.batch_decode(out.sequences, skip_special_tokens=True)
        # sequences_scores = sum(log p) / length  (length_penalty=1) -> mean token log-prob
        scores = out.sequences_scores.float().cpu().numpy()
        results = []
        for i in range(len(images)):
            t = [s.strip() for s in texts[i * k:(i + 1) * k]]
            s = scores[i * k:(i + 1) * k]
            share = np.exp(s - s.max())
            share = share / share.sum()
            guesses, seen = [], set()
            for text, sc, sh in zip(t, s, share):
                if text.lower() in seen:  # merge beams that differ only in case
                    continue
                seen.add(text.lower())
                guesses.append(OcrGuess(text=text, prob=float(sh), conf=float(math.exp(sc))))
            results.append(guesses)
        return results

    def recognize(self, crop, top_k: int = TOP_K) -> list[OcrGuess]:
        return self.recognize_batch([crop], top_k)[0]

    def greedy(self, images) -> list[str]:
        pix = self.processor(images=[to_rgb(i) for i in images], return_tensors="pt").pixel_values
        with self.torch.no_grad():
            ids = self.model.generate(pix.to(self.device), num_beams=1,
                                      max_new_tokens=self.max_new_tokens)
        return [s.strip() for s in self.processor.batch_decode(ids, skip_special_tokens=True)]


_default: Recognizer | None = None


def recognize(crop, top_k: int = TOP_K) -> list[OcrGuess]:
    """Module-level helper using the fine-tuned model if present, else the base model."""
    global _default
    if _default is None:
        from .config import MODELS_DIR
        local = MODELS_DIR / "trocr-rx"
        _default = Recognizer(local if local.exists() else OCR_MODEL)
    return _default.recognize(crop, top_k)
