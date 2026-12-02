"""Phase 10: the JSON API and the upload safety checks."""

import io

import pytest
from PIL import Image

from rxreader import config
from rxreader.app import MAX_UPLOAD_BYTES, interactions_markdown, load_image, medicines_table
from rxreader.types import OcrGuess as G

fastapi = pytest.importorskip("fastapi")
have_data = (config.PROCESSED_DIR / "brands.parquet").exists() and bool(
    list(config.DDINTER_DIR.glob("*.csv")))
example = config.EVAL_DIR / "examples" / "synthetic_prescription.png"


def test_load_image_rejects_non_images_and_huge_files():
    with pytest.raises(ValueError, match="readable image"):
        load_image(b"not an image at all")
    with pytest.raises(ValueError, match="10 MB"):
        load_image(b"0" * (MAX_UPLOAD_BYTES + 1))


def test_load_image_converts_to_rgb():
    buf = io.BytesIO()
    Image.new("L", (40, 20), 200).save(buf, format="PNG")
    assert load_image(buf.getvalue()).mode == "RGB"


class ScriptedReader:
    def __init__(self, script):
        self.script = list(script)

    def recognize_batch(self, crops):
        out, self.script = self.script[:len(crops)], self.script[len(crops):]
        return out


SCRIPT = [[G("Maclor", .6), G("Maclar", .4)], [G("Sinvatin", .7), G("Simvatin", .3)],
          [G("Napa", 1.0)], [G("Domin", .8), G("Domim", .2)], [G("tablet", 1.0)]]


@pytest.mark.skipif(not (have_data and example.exists()), reason="data not built")
def test_read_endpoint_end_to_end():
    from fastapi.testclient import TestClient

    from rxreader.app import create_api
    from rxreader.pipeline import Pipeline

    p = Pipeline(recognizer=ScriptedReader(SCRIPT))
    p.calibrator = None
    client = TestClient(create_api(p))
    assert client.get("/health").json() == {"status": "ok"}
    r = client.post("/read", files={"file": ("rx.png", example.read_bytes(), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert [m["brand"] for m in body["medicines"]] == ["Maclar", "Simvatin", "Napa", "Domin"]
    assert any(i["level"] == "Major" for i in body["interactions"])
    assert "not medical advice" in body["disclaimer"]


@pytest.mark.skipif(not have_data, reason="data not built")
def test_read_endpoint_rejects_bad_upload():
    from fastapi.testclient import TestClient

    from rxreader.app import create_api
    from rxreader.pipeline import Pipeline

    client = TestClient(create_api(Pipeline(recognizer=ScriptedReader([]))))
    r = client.post("/read", files={"file": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 400


@pytest.mark.skipif(not (have_data and example.exists()), reason="data not built")
def test_ui_helpers_mark_unsure_and_warn():
    from rxreader.pipeline import Pipeline

    p = Pipeline(recognizer=ScriptedReader(SCRIPT))
    p.calibrator = None
    result = p.read(Image.open(example).convert("RGB"))
    rows = medicines_table(result)
    assert [r[0] for r in rows] == ["Maclar", "Simvatin", "Napa", "Domin"]
    md = interactions_markdown(result)
    assert "MAJOR" in md and "Interaction data unavailable" in md


@pytest.mark.skipif(not (have_data and example.exists()), reason="data not built")
def test_realworld_scoring(tmp_path):
    import shutil

    import pandas as pd

    from rxreader.pipeline import Pipeline
    from rxreader.realworld import evaluate

    (tmp_path / "photos").mkdir()
    shutil.copy(example, tmp_path / "photos" / "rx01.png")
    labels = pd.DataFrame({"file": ["rx01.png"], "medicines": ["Maclar;Simvatin;Napa;Domin;Seclo"]})
    p = Pipeline(recognizer=ScriptedReader(SCRIPT))
    p.calibrator = None
    df, summary, fails = evaluate(labels, tmp_path / "photos", p)
    assert summary["precision"] == 1.0                 # nothing wrongly reported
    assert summary["recall"] == pytest.approx(0.8)     # Seclo was on the label but not on the page
    assert summary["wrong_medicines_reported"] == 0
    assert df.missed_names.iloc[0] == "seclo"
