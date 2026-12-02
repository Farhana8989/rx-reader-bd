# Rx Reader BD

**Reading doctors' handwritten prescriptions in Bangladesh, and flagging dangerous drug combinations.**

A phone photo of a handwritten prescription goes in. Out comes a list of the medicines it names, each with a confidence score, their generic ingredients, and warnings for any risky drug–drug interactions. When the system isn't sure about a word, it says so instead of guessing.

> 🚧 **Status:** in development. All 10 phases are built and the web app runs. Waiting on: the GPU run for Phase 6 (trained model and real accuracy) and the real-world photo test. Read the [write-up](docs/WRITEUP.md). See [PLAN.md](PLAN.md) for the build plan.

> ⚠️ **Research demo, not medical advice.** Always confirm medicines and interactions with a doctor or pharmacist.

## The problem

Handwritten prescriptions are hard to read, for patients and sometimes for pharmacists too. A misread medicine name can mean the wrong drug, and patients rarely know whether two prescribed medicines interact badly.

## How it works

```
Phone photo
  → [1] Preprocess     deskew, denoise, contrast (OpenCV)
  → [2] Detect words   PaddleOCR text detector
  → [3] Read words     fine-tuned TrOCR → top-5 guesses + probabilities
  → [4] Match drugs    RapidFuzz against ~20k Bangladeshi brand names
  → [5] Confidence     accept / ask a vision-language model / "Not sure"
  → [6] Normalise      brand → generic(s), split combinations
  → [7] Interactions   DDInter lookup on every generic pair
  → [8] Output         medicines + confidence + Major / Moderate / Minor warnings
```

The key idea: earlier work treats this as closed-set classification over 78 words. Rx Reader BD treats it as **open-vocabulary recognition**. The OCR reads letters, and the result is matched against every brand sold in Bangladesh, so it can handle medicines it never saw in training.

## Results

| Stage | Word accuracy |
| --- | --- |
| CNN baseline, EfficientNet-B0 (78 classes, BD Prescription test) | **89.6%** (top-5 96.2%) |
| TrOCR raw | _Phase 6_ |
| TrOCR + fuzzy matching | _Phase 7_ |
| + VLM fallback | _Phase 8_ |
| Real-world set (own photos) | _Phase 10_ |

## Data

| Layer | Dataset | Use | License |
| --- | --- | --- | --- |
| Handwriting | Doctor's Handwritten Prescription BD (Kaggle `mamun1113/doctors-handwritten-prescription-bd-dataset`) | 4,680 word images, 78 classes, brand + generic labels | ODbL v1.0 |
| Handwriting | RxHandBD (Mendeley Data, DOI 10.17632/dsb5r6vskg.3) | 5,578 word images, train/test split | see source |
| Full pages | Image-to-Text Bilingual Dataset from Medical Prescriptions (Mendeley Data) | End-to-end pipeline test | see source |
| Drugs | Medicine-Dataset-of-Bangladesh (Hugging Face `ArnobBot/Medicine-Dataset-of-Bangladesh`) | Brand → generic table | MIT |
| Interactions | DDInter public CSVs, all 14 ATC groups (ddinter.scbdd.com) | 234,981 drug pairs over 1,971 drugs, with severity (Major / Moderate / Minor) | CC BY-NC-SA 4.0 (non-commercial) |

Datasets are **not** committed to this repo. Download them with `python data/download.py` (see [data/README.md](data/README.md)).

### What the data shows ([notebook](notebooks/01_eda.ipynb))

<p align="center"><img src="eval/figures/bd_samples.png" alt="Sample handwritten medicine names from the BD Prescription dataset" width="760"></p>

- **262 of the 449 test words in RxHandBD never appear in training.** A fixed-class model can't read them, which is why this project uses letter-level OCR plus matching against ~14,000 real brand names.
- **The drug database links cleanly:** all 78 brand classes in the handwriting set exist in it, with matching generics.
- **Interaction lookup needs name cleaning:** only 34% of generics match DDInter by exact name ("Paracetamol" is "Acetaminophen" there, and salts like "hydrochloride" break matches). Phase 3 fixes this (below).

### Drug database ([report](eval/reports/ddinter_match.md))

`python -m rxreader.drugdb` builds one clean table of 21,714 products and 13,931 brands, splits combination drugs into ingredients, and links each ingredient to DDInter.

| Measure | Result |
| --- | --- |
| Drug products with every ingredient linked to DDInter | **83.7%** |
| Ingredients linked, weighted by how many products use them | **85.4%** |
| Handwriting-set drug generics linked | **14 / 14** |
| Fuzzy matches (all reviewed) | 2 |

Matching tries exact names first, then salt-stripped names and a verified synonym list (34 + 21 entries, each checked against DDInter by a test). Fuzzy matching is a last resort and refuses near-misses that change meaning: "vitamin C" never becomes "vitamin E", and "insulin" never becomes "inulin". Almost all unmatched ingredients are drugs DDInter doesn't list, such as domperidone, etoricoxib and gliclazide, which are common in Bangladesh but not sold in the US. The app will say **"interaction data unavailable"** for these, never "no interactions".

### Baseline (Phase 4, [report](eval/reports/baseline.md))

An ImageNet-pretrained EfficientNet-B0 classifies a word crop into one of the 78 brands. It was trained on a laptop CPU in 93 minutes.

| Test (780 images) | Result |
| --- | --- |
| Top-1 accuracy | **89.6%** |
| Top-5 accuracy | 96.2% |
| Right generic, even if the brand is wrong | 93.1% |
| Validation accuracy (best epoch) | 97.2% |

The 7.6-point drop from validation to test suggests the test set's handwriting differs from what the model learned. The hardest brands are look-alikes such as Dinafex/Disopan and Trilock/Tridosil. A fixed-class model also can't read any word outside its 78 classes, which is why the main model reads letters instead (Phase 6).

<p align="center"><img src="eval/figures/baseline_curves.png" alt="Baseline training curves" width="640"></p>

### Synthetic handwriting (Phase 5)

Real handwriting data covers only a few hundred brands, so `python -m rxreader.synth` renders 20,000 images of 2,000 real Bangladeshi brand names in 34 handwriting fonts, with messy-ink effects. TrOCR is pre-trained on these before fine-tuning on real prescriptions (Phase 6).

<p align="center"><img src="eval/figures/synthetic_samples.png" alt="Synthetic handwritten medicine names in different fonts" width="760"></p>

### Drug matcher (Phase 7)

OCR rarely reads a messy word perfectly, so `rxreader.matcher` scores every brand against all five TrOCR readings, weighted by how likely each reading is, with a weak preference for commonly prescribed brands. It returns nothing for words that aren't medicines ("tablet", doses, scribbles), and flags a match as confident only when it's clearly ahead of the runner-up.

| Reading(s) from OCR | Matched brand | Generic |
| --- | --- | --- |
| `Nap4`, `Napa`, `Naba` | Napa | Paracetamol |
| `Rivotnl`, `Rivotril` | Rivotril | Clonazepam |
| `Tab. Napa Extra 500mg` | Napa Extra | Paracetamol + Caffeine |
| `tablet` | (not a medicine) | |

On simulated OCR errors, matching lifts brand accuracy from 35.6% to 86.8%. Real numbers will come from the Phase 6 TrOCR predictions.

### Knowing when it isn't sure (Phase 8)

A wrong medicine name is worse than no answer, so every word gets a calibrated confidence: the probability that the matched brand is right, learned from validation data. Below the threshold the app says **"Not sure, please confirm with a pharmacist"**. Before giving up, it asks a second reader, a vision-language model (Qwen2.5-VL, or optionally Claude Haiku 5.5). That reader's answer only counts if it agrees with one of the OCR's own candidates, so it can settle a doubt but never invent a new medicine.

<p align="center"><img src="eval/figures/confidence_simulated.png" alt="Reliability diagram and coverage vs accuracy curve" width="760"></p>

The chart above uses simulated OCR errors; the real one comes from the Phase 6 GPU run.

### The full pipeline (Phase 9)

```bash
python -m rxreader.pipeline photo.jpg                        # add --second-reader qwen or claude
```

On a synthetic test prescription (real Bangladeshi brands, handwriting fonts, ruled paper, tilted 3°), using the base TrOCR model before fine-tuning:

<p align="center"><img src="eval/examples/synthetic_prescription.png" alt="Synthetic handwritten prescription with Maclar, Simvatin, Napa, Domin and the word tablet" width="620"></p>

```
MEDICINES
  Maclar             Clarithromycin
  Simvatin           Simvastatin
  Napa               Paracetamol
  Domin              Domperidone Maleate
INTERACTIONS
  MAJOR     clarithromycin + simvastatin
  LISTED (severity unknown) acetaminophen + clarithromycin
  LISTED (severity unknown) acetaminophen + simvastatin
  interaction data unavailable for: domperidone maleate
Research demo, not medical advice. Always confirm medicines and interactions with a doctor or pharmacist.
```

**Safety checks:** a test set of 20 well-known dangerous combinations (for example warfarin + aspirin, sildenafil + nitroglycerin, clarithromycin + simvastatin), written the way Bangladeshi labels name them. All 20 are caught as Major.

### Web app (Phase 10)

```bash
pip install -e ".[ml,app]"
python -m rxreader.app            # upload-a-photo UI on http://127.0.0.1:7860
python -m rxreader.app --api      # JSON API: POST /read with an image file
```

Uploads are limited to 10 MB and checked to be real images; photos are processed in memory and not stored. The `space/` folder is ready to deploy as a free [Hugging Face Space](https://huggingface.co/spaces).

## Tech stack

Python 3.11 · PyTorch · Hugging Face Transformers (TrOCR) · timm (EfficientNet) · OpenCV · PaddleOCR · RapidFuzz · pandas · FastAPI · Gradio · Weights & Biases · Hugging Face Spaces

## Project structure

```
rx-reader-bd/
├── data/          download instructions and scripts (datasets are git-ignored)
├── notebooks/     EDA and experiments
├── src/rxreader/  the pipeline, one module per stage
├── eval/          metrics, calibration plots, safety test cases
├── tests/         unit and end-to-end tests
├── space/         Hugging Face Space (deployable app)
├── docs/          project write-up
├── PLAN.md        the build plan, phase by phase
└── requirements.txt
```

## Run it locally

```bash
git clone https://github.com/Farhana8989/rx-reader-bd.git
cd rx-reader-bd
python -m venv .venv
.venv\Scripts\activate        # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python -m pytest
```

## Author

**Farhana Akter** · [Portfolio](https://farhana8989.github.io) · [LinkedIn](https://www.linkedin.com/in/farhana-akter-nusrat)
