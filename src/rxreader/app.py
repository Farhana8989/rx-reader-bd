"""Phase 10: the web app. A Gradio UI and a FastAPI JSON endpoint over the same pipeline.

    python -m rxreader.app                 # Gradio UI on http://127.0.0.1:7860
    python -m rxreader.app --api           # FastAPI on http://127.0.0.1:8000  (POST /read)

Settings (environment variables)
    RX_MODEL          TrOCR checkpoint: local path or Hugging Face id (default: models/trocr-rx,
                      else microsoft/trocr-base-handwritten)
    RX_SECOND_READER  none (default), qwen or claude
    RX_HOME           project folder holding data/, models/, eval/ (for pip installs)
"""


import io
import os
from dataclasses import asdict

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .pipeline import DISCLAIMER, Pipeline, format_result
from .types import PrescriptionResult

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 40_000_000
COLOURS = {"accepted": (46, 160, 67), "verified": (46, 160, 67), "corrected": (46, 160, 67),
           "not_sure": (219, 141, 0), "not_a_medicine": (150, 150, 150)}

_pipeline: Pipeline | None = None


def get_pipeline() -> Pipeline:
    global _pipeline
    if _pipeline is None:
        from .config import MODELS_DIR, OCR_MODEL
        from .recognize import Recognizer

        model = os.environ.get("RX_MODEL") or (
            MODELS_DIR / "trocr-rx" if (MODELS_DIR / "trocr-rx").exists() else OCR_MODEL)
        reader = None
        choice = os.environ.get("RX_SECOND_READER", "none").lower()
        if choice == "qwen":
            from .fallback import QwenReader
            reader = QwenReader()
        elif choice == "claude":
            from .fallback import ClaudeReader
            reader = ClaudeReader()
        _pipeline = Pipeline(recognizer=Recognizer(model), second_reader=reader)
    return _pipeline


def load_image(data: bytes) -> Image.Image:
    """Open an uploaded image safely: size limits, real image check, EXIF rotation, RGB."""
    from PIL import ImageOps

    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError("Image is larger than 10 MB.")
    Image.MAX_IMAGE_PIXELS = MAX_PIXELS
    try:
        img = Image.open(io.BytesIO(data))
        img.verify()
        img = Image.open(io.BytesIO(data))
    except Exception as e:
        raise ValueError("That file isn't a readable image.") from e
    return ImageOps.exif_transpose(img).convert("RGB")


def annotate(gray: np.ndarray, result: PrescriptionResult) -> Image.Image:
    img = Image.fromarray(gray).convert("RGB")
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 16)
    except OSError:
        font = ImageFont.load_default(size=16)
    for w in result.words:
        c = COLOURS.get(w.status, (150, 150, 150))
        b = w.box
        d.rectangle([b.x, b.y, b.x + b.w, b.y + b.h], outline=c, width=3)
        label = w.brand or ("?" if w.status == "not_sure" else "")
        if label:
            tw = d.textlength(label, font=font)
            d.rectangle([b.x, b.y - 20, b.x + tw + 8, b.y], fill=c)
            d.text((b.x + 4, b.y - 19), label, fill=(255, 255, 255), font=font)
    return img


def medicines_table(result: PrescriptionResult) -> list[list[str]]:
    rows = []
    for w in result.words:
        if w.status == "not_a_medicine":
            continue
        status = {"accepted": "Read", "verified": "Read (double-checked)",
                  "corrected": "Read (corrected by second reader)",
                  "not_sure": "Not sure: confirm with a pharmacist"}[w.status]
        conf = f"{w.confidence:.0%}" if w.confidence is not None else ""
        name = w.brand or f"'{w.guesses[0].text}'? could be {', '.join(w.candidates)}"
        rows.append([name, w.generic, status, conf])
    return rows


def interactions_markdown(result: PrescriptionResult) -> str:
    if not result.medicines:
        return "No medicines were read with enough confidence to check interactions."
    lines = []
    for i in result.interactions:
        icon = {"Major": "🔴 **MAJOR**", "Moderate": "🟠 Moderate", "Minor": "🟡 Minor"}.get(
            i.level, "⚪ Listed, severity unknown")
        lines.append(f"- {icon}: {i.drug_a} + {i.drug_b}")
    if not lines:
        lines.append("- No interactions found between the medicines read with confidence.")
    if result.interaction_data_unavailable:
        lines.append("\n**Interaction data unavailable** (not in DDInter, so not checked): "
                     + ", ".join(result.interaction_data_unavailable))
    if result.uncertain_words:
        lines.append("\nWords marked *not sure* were **not** included in this check.")
    return "\n".join(lines)


# ---------------------------------------------------------------- Gradio
def build_ui():
    import gradio as gr

    from .config import EVAL_DIR

    def run(image: Image.Image | None):
        if image is None:
            return None, [], "Upload a photo of a prescription first.", ""
        p = get_pipeline()
        result = p.read(image.convert("RGB"))
        return (annotate(p.last_image, result), medicines_table(result),
                interactions_markdown(result), format_result(result))

    example = EVAL_DIR / "examples" / "synthetic_prescription.png"
    with gr.Blocks(title="Rx Reader BD") as ui:
        gr.Markdown("# Rx Reader BD\nRead a handwritten prescription from Bangladesh and check "
                    "the medicines for dangerous interactions.")
        gr.Markdown(f"> ⚠️ **{DISCLAIMER}**")
        with gr.Row():
            with gr.Column():
                inp = gr.Image(type="pil", label="Prescription photo", sources=["upload", "webcam"])
                btn = gr.Button("Read prescription", variant="primary")
                if example.exists():
                    gr.Examples([[str(example)]], inputs=inp, label="Try a synthetic example")
                gr.Markdown("Photos are processed in memory and not stored. Please blur names and "
                            "phone numbers before uploading someone else's prescription.")
            with gr.Column():
                out_img = gr.Image(label="What was read (green = medicine, amber = not sure)")
                table = gr.Dataframe(headers=["Medicine", "Generic", "Status", "Confidence"],
                                     label="Medicines", wrap=True)
                inter = gr.Markdown(label="Interactions")
                with gr.Accordion("Plain-text report", open=False):
                    txt = gr.Textbox(lines=12, show_label=False)
        btn.click(run, inputs=inp, outputs=[out_img, table, inter, txt])
    return ui


# ---------------------------------------------------------------- FastAPI
def create_api(pipeline: Pipeline | None = None):
    from fastapi import FastAPI, File, HTTPException, UploadFile

    api = FastAPI(title="Rx Reader BD", description=DISCLAIMER, version="0.1.0")

    @api.get("/health")
    def health():
        return {"status": "ok"}

    @api.post("/read")
    async def read(file: UploadFile = File(...)):
        data = await file.read()
        try:
            img = load_image(data)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        p = pipeline or get_pipeline()
        result = p.read(img)
        out = asdict(result)
        out["medicines"] = [asdict(w) for w in result.medicines]
        out["disclaimer"] = DISCLAIMER
        return out

    return api


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--api", action="store_true", help="serve the JSON API instead of the UI")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int)
    args = ap.parse_args()
    if args.api:
        import uvicorn
        uvicorn.run(create_api(), host=args.host, port=args.port or 8000)
    else:
        build_ui().launch(server_name=args.host, server_port=args.port or 7860)


if __name__ == "__main__":
    main()
