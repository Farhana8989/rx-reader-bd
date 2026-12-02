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
└── synthetic/             generated handwriting images (Phase 5)
```

## Sources

| Folder | Where to get it | Notes |
| --- | --- | --- |
| `bd_prescription/` | Kaggle: `mamun1113/doctors-handwritten-prescription-bd-dataset` | 4,680 word crops, 78 classes, brand + generic labels. ODbL v1.0 |
| `rxhandbd/` | Mendeley Data, DOI `10.17632/dsb5r6vskg.3` | 5,578 word crops, 4,463 train / 1,115 test, labels CSV per split |
| `bilingual_pages/` | Mendeley Data: "Image-to-Text Bilingual Dataset from Medical Prescriptions" | Full pages with Bangla + English transcriptions |
| `medicine_bd/` | Hugging Face: `ArnobBot/Medicine-Dataset-of-Bangladesh` | `medicine.csv`, `generic.csv`, `indication.csv`, `manufacturer.csv`. MIT |
| `ddinter/` | https://ddinter2.scbdd.com (Download page) | Drug–drug interactions with mechanism and management text. CC BY-NC-SA 4.0, non-commercial only |

## Quick download (where a CLI exists)

```bash
# Kaggle (needs ~/.kaggle/kaggle.json)
kaggle datasets download -d mamun1113/doctors-handwritten-prescription-bd-dataset -p data/raw/bd_prescription --unzip

# Hugging Face
huggingface-cli download ArnobBot/Medicine-Dataset-of-Bangladesh --repo-type dataset --local-dir data/raw/medicine_bd
```

RxHandBD, the bilingual pages and DDInter are downloaded by hand from their websites.

## Ethics

Real prescriptions collected for the Phase 10 test set are used only with the owner's consent, with names, phone numbers and other personal details blurred before they are saved.
