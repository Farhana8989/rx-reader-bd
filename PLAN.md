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
- EfficientNet-B0 (ImageNet weights) on the 78 classes
- Stratified split, standard augmentation, early stopping
- Log accuracy and confusion matrix to W&B

### Phase 5: Synthetic data
- [x] `python -m rxreader.synth` renders 2,000 real brand names × 10 fonts = 20,000 images (46 MB, ~5 min on a laptop CPU)
- [x] Vocabulary: all 78 handwriting-set brands + every RxHandBD training word that is a real brand + the most common brands
- [x] 34 handwriting fonts (32 Google Fonts families, OFL / Apache 2.0), fetched by `data/download.py` with their licences
- [x] Realism: case changes, doses and forms ("Tab", "500mg"), per-letter baseline and spacing jitter, slant, squeeze, rotation, stroke width, paper texture and gradient, ruled lines, blur, low-resolution resampling, JPEG artefacts
- [x] Legibility guard: thin script fonts are rendered larger and never thinned; faint words are thickened. A test renders every font
- Note: no Albumentations needed; everything is Pillow + NumPy

### Phase 6: Main OCR model
- Fine-tune `microsoft/trocr-base-handwritten`: synthetic first, then real data
- Beam search for top-5 guesses with sequence probabilities
- Metrics: CER, word accuracy, top-5 accuracy, with and without synthetic data

### Phase 7: Drug matcher
- RapidFuzz over TrOCR's top-5 guesses against all brand names
- Score = OCR probability × match score × brand popularity
- Report the accuracy gain over raw OCR

### Phase 8: Confidence + fallback
- Temperature scaling, reliability diagram
- Pick the "not sure" threshold from the coverage vs accuracy curve
- Qwen2.5-VL-7B (4-bit) as a second reader for low-confidence words; compare accuracy, speed and cost (optionally against Claude Haiku 5.5 vision)

### Phase 9: Full pipeline
- PaddleOCR detection on full pages → recognise → match → normalise → interactions
- `eval/dangerous_pairs.csv` with 20 known dangerous pairs (e.g. warfarin + aspirin, clarithromycin + simvastatin); all must be caught
- The pipeline never guesses silently: uncertain words are flagged, and interactions still run on confident ones

### Phase 10: App + real-world test + write-up
- 30–50 real prescriptions collected with consent, personal details blurred
- FastAPI backend + Gradio UI, deployed on Hugging Face Spaces
- Clear "research demo, not medical advice" disclaimer
- README results table, "Where it fails" section with 5 examples, 2-minute demo video

## Conventions

- Python 3.11, type hints, small functions, `ruff` formatting
- Datasets and model weights are never committed (see `.gitignore`)
- Commit messages: `Phase N: <what changed>`
