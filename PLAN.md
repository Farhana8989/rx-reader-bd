# Rx Reader BD: Build Plan

Ten small phases. Each one ends with something that works and is committed. A phase starts with: *"Read PLAN.md. We are on Phase N."*

GPU phases (4, 6, 8) are run as notebooks on a free Kaggle or Colab T4. The results are logged to Weights & Biases and summarised back in the repo.

| # | Phase | Days | Claude model | Main tool / model | Done when |
| --- | --- | --- | --- | --- | --- |
| 1 | Project setup | 1 | Haiku 5.5 | Python 3.11, PyTorch, Transformers | Repo pushed, README states the goal, tests pass |
| 2 | Data collection + EDA | 2 | Sonnet 5.5 | pandas, matplotlib | EDA notebook with class balance and sample images |
| 3 | Drug database cleaning | 3 | Opus 5.5 | pandas, RapidFuzz | One clean brand/generic table; > 90% of generics match DDInter |
| 4 | Baseline model | 2 | Sonnet 5.5 | EfficientNet-B0 (timm) | Baseline accuracy logged |
| 5 | Synthetic data | 2 | Sonnet 5.5 | Pillow, Albumentations, handwriting fonts | ~20,000 synthetic word images |
| 6 | Main OCR model | 4 | Opus 5.5 | TrOCR-base-handwritten (fallback: trocr-small) | CER, word accuracy and top-5 vs the baseline |
| 7 | Drug matcher | 2 | Sonnet 5.5 | RapidFuzz | Accuracy gain over raw OCR shown |
| 8 | Confidence + fallback | 3 | Opus 5.5 | Temperature scaling, Qwen2.5-VL-7B (4-bit) | Reliability diagram + coverage vs accuracy curve |
| 9 | Full pipeline | 3 | Sonnet 5.5 (code), Opus 5.5 (safety review) | PaddleOCR detector, DDInter | Photo in → medicines + warnings out; 20 known dangerous pairs all caught |
| 10 | App + real-world test + write-up | 4 | Sonnet 5.5 (app), Opus 5.5 (write-up) | FastAPI, Gradio, HF Spaces | Live demo link, README results table, 2-minute video |

## Phase details

### Phase 1: Project setup
- [x] Repo structure (`data/`, `notebooks/`, `src/rxreader/`, `app/`, `eval/`, `tests/`)
- [x] `requirements.txt` split into core and GPU/heavy extras
- [x] README with the goal, architecture and data sources
- [x] Pipeline module stubs with clear inputs and outputs
- [x] `config.py` with all paths in one place
- [x] Smoke test that imports every module

### Phase 2: Data collection + EDA
- [x] `data/download.py` downloads four datasets into `data/raw/` with one command
- [x] Notebook `notebooks/01_eda.ipynb`: images per class, image sizes, label format, sample grids
- [x] Check brand ↔ generic labels in the handwriting set against the drug table
- [x] Findings table at the end of the notebook; figures in `eval/figures/`
- [ ] Bilingual full-page dataset: download by hand before Phase 9

### Phase 3: Drug database cleaning
- [x] `python -m rxreader.drugdb` builds `drugs.parquet` (products), `brands.parquet` (with popularity for Phase 7) and `ingredients.parquet`
- [x] Split combination generics ("Paracetamol + Caffeine") into ingredient lists
- [x] Normalise names (spelling, salt words, verified synonym map) and match them to DDInter; strict, meaning-preserving fuzzy fallback
- [x] Report: `eval/reports/ddinter_match.md`, plus unmatched and fuzzy lists for review
- [x] Found and fetched the 5 DDInter files missing from the download page (C, G, J, N, S)
- Result: 83.7% of drug products fully linked, 85.4% product-weighted ingredient coverage, 14/14 handwriting generics. The original "> 90% of generics" target isn't reachable: the remaining drugs are absent from DDInter itself (mostly non-US drugs such as domperidone and etoricoxib). Phase 9 must show "interaction data unavailable" for them.

### Phase 4: Baseline model
- [x] `python -m rxreader.baseline`: EfficientNet-B0 (ImageNet weights, 1-channel 64×256 input) on the 78 classes; runs on CPU or GPU
- [x] Affine, blur and contrast augmentation, one-cycle LR, label smoothing, early stopping on validation accuracy
- [x] Report with metrics, hardest classes and most-confused pairs (`eval/reports/baseline.md`)
- Result (CPU, 93 min): **89.6% test accuracy**, 96.2% top-5, macro F1 0.890; 97.2% best validation
- Note: metrics are written to JSON and a Markdown report rather than W&B, so they live in the repo

### Phase 5: Synthetic data
- [x] `python -m rxreader.synth` renders 2,000 real brand names × 10 fonts = 20,000 images (46 MB, ~5 min on a laptop CPU)
- [x] Vocabulary: all 78 handwriting-set brands + every RxHandBD training word that is a real brand + the most common brands
- [x] 34 handwriting fonts (32 Google Fonts families, OFL / Apache 2.0), fetched by `data/download.py` with their licences
- [x] Realism: case changes, doses and forms ("Tab", "500mg"), per-letter baseline and spacing jitter, slant, squeeze, rotation, stroke width, paper texture and gradient, ruled lines, blur, low-resolution resampling, JPEG artefacts
- [x] Legibility guard: thin script fonts are rendered larger and never thinned; faint words are thickened. A test renders every font
- Note: no Albumentations needed; everything is Pillow + NumPy

### Phase 6: Main OCR model
- [x] `rxreader.ocr_data`: one table of word crops; RxHandBD train split 90/10 into train/val; unreadable `???` labels dropped; test words never seen in training are flagged "unseen"
- [x] `python -m rxreader.trocr_train`: fine-tune `microsoft/trocr-base-handwritten`, 1 epoch synthetic then 8 epochs real; best checkpoint by validation CER; mixed precision on GPU
- [x] `rxreader.recognize.Recognizer`: beam search, top-5 readings, each with its share of probability and mean token confidence
- [x] Metrics: CER, word accuracy, top-5, per dataset and on unseen words; test predictions saved for Phase 7
- [x] Smoke-tested end to end on CPU (16 images per split), which caught an evaluation crash before any GPU time was spent
- [x] `notebooks/03_trocr.ipynb`: zero-shot, main run and no-synthetic ablation on a Kaggle T4, then zips the results
- [ ] Run the notebook on Kaggle and bring back `phase6_results.zip`

### Phase 7: Drug matcher
- [x] `rxreader.matcher.Matcher`: RapidFuzz over all top-5 readings against ~13,900 brand names
- [x] Score = Σ OCR probability × similarity³ × popularity^0.15 (log-scaled product count only breaks near-ties)
- [x] Strips doses and form words ("Tab.", "500mg") but keeps brand suffixes ("Napa Extra" ≠ "Napa")
- [x] Returns None for non-drug words; marks a match confident only with high similarity and a clear margin over the runner-up
- [x] `python -m rxreader.matcher_eval`: raw OCR vs matched accuracy, top-5, accuracy when confident, false claims on non-brand words
- Simulated OCR errors (handwriting confusions on real test labels): 35.6% raw → **86.8% matched**, 99.8% accurate when confident, 4.2% of non-brand words wrongly claimed
- [ ] Re-run on real TrOCR predictions once Phase 6 has run on a GPU

### Phase 8: Confidence + fallback
- [x] `rxreader.confidence`: six signals per word (OCR beam share, OCR token confidence, match score, similarity, margin, beam agreement) → logistic calibration (Platt scaling over features) → P(correct)
- [x] Fitted on validation predictions only; threshold = lowest one reaching 97% validation accuracy (max coverage); reported on test with ECE, Brier, reliability diagram and coverage-vs-accuracy curve
- [x] Non-brand words count as negatives, so the model learns not to claim a brand for "tablet" or a dose
- [x] `rxreader.fallback`: second reader for low-confidence words, Qwen2.5-VL-7B (4-bit, free on a T4) or Claude Haiku 5.5 (API, cost tracked). Its answer is trusted only if it agrees with one of the OCR's own candidates, so it can never introduce a new medicine
- [x] Phase 6 now also saves validation predictions; the Kaggle notebook runs Phases 6, 7 and 8 in one session
- Simulated OCR errors: ECE 0.036; 51% of words accepted at 96.6% accuracy; 1.75% of words wrongly accepted
- [ ] Real numbers from the Kaggle run
- Note: temperature scaling needs per-token logits; calibrating the combined OCR + matcher signals is more useful here because the decision is about the matched brand, not the raw text

### Phase 9: Full pipeline
- [x] `rxreader.preprocess`: grayscale, shadow removal, denoising, contrast (CLAHE), deskew
- [x] `rxreader.detect`: OpenCV word detector (adaptive threshold, ruled-line removal, letter-height-aware smearing, speck filter, reading order). Finds all 6 words on 10/10 synthetic test pages
- [x] `rxreader.interactions`: all DDInter pairs, most severe first; ingredients DDInter lacks are listed as "interaction data unavailable", never "safe"
- [x] `eval/dangerous_pairs.csv`: 20 known dangerous pairs, written the way Bangladeshi labels write them ("Warfarin Sodium", "Glyceryl Trinitrate"); **all 20 caught as Major** (30 candidates checked, 28 rated Major by DDInter)
- [x] `python -m rxreader.pipeline photo.jpg`: photo → medicines, "not sure" words, interactions, disclaimer; `--second-reader qwen|claude`; `--json`
- [x] Safety: uncertain words are never guessed; interactions run only on confident medicines; form/dose-only words are not medicines
- [x] End-to-end tests with a scripted reader, and a CLI run with the real TrOCR base model on a synthetic page (all 4 medicines and the Major interaction found)
- [ ] PaddleOCR detector vs the OpenCV one, on the bilingual full-page dataset (download by hand from Mendeley Data)

### Phase 10: App + real-world test + write-up
- [x] `python -m rxreader.app`: Gradio UI (photo or webcam → annotated page, medicines table, interactions, plain-text report) and `--api` FastAPI JSON endpoint; 10 MB limit, real-image check, EXIF rotation, nothing stored
- [x] Tested in the browser with the real TrOCR model: all 4 medicines and the Major interaction shown
- [x] `space/`: Hugging Face Space that pip-installs this repo, downloads only the app data (42 MB) and builds the drug table on start; simulated from an empty folder
- [x] Installable package (`pip install -e ".[ml,app]"`); `RX_HOME` for pip installs; download moved into the package (`--only drugs ddinter`)
- [x] `python -m rxreader.realworld`: precision, recall, wrong medicines and "not sure" counts on labelled photos; consent-and-blur guide in `eval/realworld/README.md`; photos and labels git-ignored; failure gallery only with `--publish-failures`
- [x] Disclaimer on every result, in the UI, the API and the CLI
- [x] Write-up: `docs/WRITEUP.md`; MIT licence for the code (data keeps its own licences)
- [ ] Create the Hugging Face Space and set `RX_MODEL` (needs Farhana's Hugging Face account)
- [ ] Collect 30–50 real prescriptions with consent, run the real-world test, fill the "Where it fails" section
- [ ] Record a 2-minute demo video

## Conventions

- Python 3.11, type hints, small functions, `ruff` formatting
- Datasets and model weights are never committed (see `.gitignore`)
- Commit messages: `Phase N: <what changed>`
