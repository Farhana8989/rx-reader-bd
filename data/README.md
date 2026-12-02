# Data

Datasets are not stored in git. Download them into `data/raw/` with the layout below (Phase 2).

```
data/
├── raw/
│   ├── bd_prescription/   Doctor's Handwritten Prescription BD (Kaggle)
│   ├── rxhandbd/          RxHandBD (Mendeley Data)
│   ├── bilingual_pages/   Image-to-Text Bilingual Dataset from Medical Prescriptions (Mendeley Data)
│   ├── medicine_bd/       Medicine-Dataset-of-Bangladesh (Hugging Face)
│   └── ddinter/           DDInter 2.0 downloads
├── processed/             cleaned tables (Phase 3)
├── fonts/                 handwriting fonts + licences (Phase 5)
└── synthetic/             generated handwriting images (Phase 5)
```

## Sources

| Folder | Where to get it | Notes |
| --- | --- | --- |
| `bd_prescription/` | Kaggle: `mamun1113/doctors-handwritten-prescription-bd-dataset` | 4,680 word crops, 78 classes, brand + generic labels. ODbL v1.0 |
| `rxhandbd/` | Mendeley Data, DOI `10.17632/dsb5r6vskg.3` | 5,578 word crops, 4,463 train / 1,115 test, labels CSV per split |
| `bilingual_pages/` | Mendeley Data: "Image-to-Text Bilingual Dataset from Medical Prescriptions" | Full pages with Bangla + English transcriptions |
| `medicine_bd/` | Hugging Face: `ArnobBot/Medicine-Dataset-of-Bangladesh` | `medicine.csv`, `generic.csv`, `indication.csv`, `manufacturer.csv`. MIT |
| `ddinter/` | https://ddinter.scbdd.com (Download page) | 234,981 drug pairs with severity levels across 14 ATC-group files (the page links only 9; the script fetches all 14). CC BY-NC-SA 4.0, non-commercial only |

## Download

One command fetches four of the five datasets (about 140 MB) and verifies RxHandBD's checksum:

```bash
python data/download.py
python data/download.py --only drugs ddinter   # just what the app needs
```

| Folder | Source used by the script | Files |
| --- | --- | --- |
| `bd_prescription/` | Hugging Face Parquet mirror of the Kaggle set (`lance-format/handwriting-ocr`) | `train/validation/test.parquet`; images are PNG bytes in the `image` column |
| `rxhandbd/` | Mendeley Data public file `RxHandBD-ML.zip` (SHA-256 checked) | `RxHandBD-ML/Train_Set`, `Test_Set`, `Train_Label.csv`, `Test_Label.csv` |
| `medicine_bd/` | Hugging Face `ArnobBot/Medicine-Dataset-of-Bangladesh` | 6 CSVs |
| `ddinter/` | DDInter public downloads, one CSV per ATC group (A, B, C, D, G, H, J, L, M, N, P, R, S, V) | columns `DDInterID_A, Drug_A, DDInterID_B, Drug_B, Level` |

The script also downloads 34 handwriting-style fonts (32 Google Fonts families, OFL / Apache 2.0) with their licence files into `fonts/`, for the synthetic data in Phase 5.

The bilingual full-page dataset is downloaded by hand from Mendeley Data; it's needed only in Phase 9.

## Ethics

Real prescriptions collected for the Phase 10 test set are used only with the owner's consent, with names, phone numbers and other personal details blurred before they are saved.
