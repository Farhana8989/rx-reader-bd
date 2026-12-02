"""Stage 5b: a second reader for words the OCR isn't sure about (Phase 8).

Low-confidence words go to a vision-language model (VLM). Its reading is trusted only when it
agrees with the OCR's own candidates:

    VLM's brand == OCR's top brand           -> accept  ("verified")
    VLM's brand is another OCR candidate     -> accept the VLM's choice  ("corrected")
    anything else                            -> "Not sure: please confirm with a pharmacist"

So the VLM can break a tie or fix a near-miss, but it can never introduce a medicine the OCR
didn't see.

Backends
    qwen    Qwen2.5-VL-7B-Instruct in 4-bit (free; needs a GPU with ~8 GB, e.g. Kaggle T4)
    claude  Claude Haiku 5.5 through the Anthropic API (needs ANTHROPIC_API_KEY or `ant auth
            login`; billed per call)

Usage:
    python -m rxreader.fallback --backend qwen --tag synth_real
    python -m rxreader.fallback --backend claude --tag synth_real --max-words 200
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import time

import pandas as pd
from PIL import Image

from . import config
from .matcher import Matcher
from .types import OcrGuess

PROMPT = (
    "This image is one handwritten word cropped from a doctor's prescription in Bangladesh. "
    "It is usually a medicine brand name, sometimes with a dose. {hint}"
    "Reply with only the text written in the image, nothing else. "
    "If you cannot read it, reply UNREADABLE."
)
CLAUDE_MODEL = "claude-haiku-5-5"
QWEN_MODEL = config.VLM_FALLBACK_MODEL


def hint_text(candidates: list[str]) -> str:
    if not candidates:
        return ""
    return "It may be one of these, but only if it really looks like it: " + ", ".join(candidates) + ". "


# ---------------------------------------------------------------- backends
class QwenReader:
    def __init__(self, model_id: str = QWEN_MODEL):
        import torch
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model_id, max_pixels=512 * 28 * 28)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id, device_map="auto",
            quantization_config=BitsAndBytesConfig(load_in_4bit=True,
                                                   bnb_4bit_compute_dtype=torch.float16)).eval()

    def read(self, image: Image.Image, candidates: list[str]) -> str:
        msgs = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": PROMPT.format(hint=hint_text(candidates))}]}]
        text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image], return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=16, do_sample=False)
        new = out[:, inputs.input_ids.shape[1]:]
        return self.processor.batch_decode(new, skip_special_tokens=True)[0].strip()


class ClaudeReader:
    """Claude Haiku 5.5 as the second reader. Tracks token usage so the cost can be reported."""

    def __init__(self, model: str = CLAUDE_MODEL):
        import anthropic

        self.anthropic = anthropic
        self.client = anthropic.Anthropic()  # ANTHROPIC_API_KEY or an `ant auth login` profile
        self.model = model
        self.input_tokens = 0
        self.output_tokens = 0

    def read(self, image: Image.Image, candidates: list[str]) -> str:
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        data = base64.standard_b64encode(buf.getvalue()).decode("utf-8")
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=2000,
                output_config={"effort": "low"},
                messages=[{"role": "user", "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                 "data": data}},
                    {"type": "text", "text": PROMPT.format(hint=hint_text(candidates))}]}],
            )
        except self.anthropic.RateLimitError:
            time.sleep(20)
            return self.read(image, candidates)
        except self.anthropic.APIStatusError as e:
            print(f"  Claude API error {e.status_code}: {e.message}")
            return ""
        except self.anthropic.APIConnectionError:
            print("  network error reaching the Claude API")
            return ""
        self.input_tokens += response.usage.input_tokens
        self.output_tokens += response.usage.output_tokens
        if response.stop_reason == "refusal":
            return ""
        return next((b.text.strip() for b in response.content if b.type == "text"), "")

    def cost_usd(self) -> float:
        # Claude Haiku 5.5: $0.10 / $0.50 per million input / output tokens (prompts < 100K)
        return self.input_tokens * 0.10 / 1e6 + self.output_tokens * 0.50 / 1e6


# ---------------------------------------------------------------- decision rule
def resolve(ocr_guesses: list[OcrGuess], vlm_text: str, m: Matcher) -> tuple[str | None, str]:
    """Combine OCR and VLM. Returns (brand key or None, status)."""
    ranked = m.rank(ocr_guesses, limit=5)
    if not ranked:
        return None, "not_sure"
    if not vlm_text or vlm_text.upper().startswith("UNREADABLE"):
        return None, "not_sure"
    v = m.rank([OcrGuess(vlm_text, 1.0)], limit=1)
    if not v or v[0].similarity < 0.85:
        return None, "not_sure"
    if v[0].key == ranked[0].key:
        return ranked[0].key, "verified"
    if v[0].key in {c.key for c in ranked}:
        return v[0].key, "corrected"
    return None, "not_sure"


# ---------------------------------------------------------------- evaluation
def main() -> None:
    from .confidence import guesses_of
    from .ocr_data import load_all
    from .trocr_train import open_image

    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["qwen", "claude"], required=True)
    ap.add_argument("--tag", default="synth_real")
    ap.add_argument("--max-words", type=int, default=0, help="cap words sent to the VLM")
    args = ap.parse_args()

    res = config.EVAL_DIR / "results"
    pred = pd.read_csv(res / f"trocr_{args.tag}_test_predictions.csv", keep_default_na=False)
    conf = pd.read_csv(res / f"confidence_{args.tag}_test.csv", keep_default_na=False)
    calib = json.loads((res / f"confidence_{args.tag}.json").read_text(encoding="utf-8"))
    t = calib["threshold"]
    test = load_all()
    test = test[test.split == "test"].reset_index(drop=True)
    assert len(test) == len(pred) and (test.text.values == pred.text.values).all(), \
        "test split order changed since Phase 6; re-run trocr_train"

    m = Matcher()
    low = conf.index[conf.confidence < t].tolist()
    if args.max_words:
        low = low[:args.max_words]
    reader = QwenReader() if args.backend == "qwen" else ClaudeReader()
    print(f"{len(low)} low-confidence test words -> {args.backend}")

    rows, t0 = [], time.time()
    for n, i in enumerate(low, 1):
        guesses = guesses_of(pred.iloc[i].to_dict())
        cands = [c.brand for c in m.rank(guesses, limit=5)]
        text = reader.read(open_image(test.iloc[i]), cands)
        key, status = resolve(guesses, text, m)
        gold = conf.gold.iloc[i]
        rows.append({"row": i, "text": pred.text.iloc[i], "vlm": text, "status": status,
                     "brand": key, "correct": key == gold if key else None,
                     "ocr_was_right": bool(conf.correct.iloc[i] in (True, "True"))})
        if n % 50 == 0:
            print(f"  {n}/{len(low)}  {time.time() - t0:.0f}s", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(res / f"fallback_{args.backend}_{args.tag}.csv", index=False)
    accepted = out[out.status != "not_sure"]
    n_all = len(conf)
    base_accept = int((conf.confidence >= t).sum())
    base_right = int(((conf.confidence >= t) & conf.correct.isin([True, "True"])).sum())
    summary = {
        "backend": args.backend, "model": CLAUDE_MODEL if args.backend == "claude" else QWEN_MODEL,
        "low_confidence_words_sent": len(out),
        "rescued": int(len(accepted)),
        "rescued_accuracy": round(float(accepted.correct.mean()), 4) if len(accepted) else None,
        "verified": int((out.status == "verified").sum()),
        "corrected": int((out.status == "corrected").sum()),
        "still_not_sure": int((out.status == "not_sure").sum()),
        "coverage_before": round(base_accept / n_all, 4),
        "coverage_after": round((base_accept + len(accepted)) / n_all, 4),
        "accuracy_accepted_before": round(base_right / max(base_accept, 1), 4),
        "accuracy_accepted_after": round((base_right + int(accepted.correct.sum()))
                                         / max(base_accept + len(accepted), 1), 4),
        "seconds_per_word": round((time.time() - t0) / max(len(out), 1), 2),
    }
    if args.backend == "claude":
        summary["cost_usd"] = round(reader.cost_usd(), 4)
    (res / f"fallback_{args.backend}_{args.tag}.json").write_text(json.dumps(summary, indent=2),
                                                                   encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
