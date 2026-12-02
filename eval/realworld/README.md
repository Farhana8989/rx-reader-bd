# Real-world test set (Phase 10)

30–50 real handwritten prescriptions, used only to measure how the app does outside the lab. **The photos and labels are never committed to git** (`eval/realworld/photos/`, `labels.csv` and `results.csv` are git-ignored).

## Collecting photos ethically

1. **Ask first.** Only use a prescription if its owner agrees, after you explain it's for a student research project and won't be shared.
2. **Blur personal details before saving:** patient name, age, phone number, address, and the doctor's name, signature and registration number. Keep only the medicine lines.
3. **Photograph normally,** on a phone, in ordinary light, the way a patient would. Don't retake bad photos; messy ones are the point.
4. **Store the photos only on your own computer,** in `eval/realworld/photos/`.

## Labelling

Write `eval/realworld/labels.csv` with one row per photo. List the brand names as printed on the medicine strips, or as a pharmacist reads them, separated by `;`:

```csv
file,medicines
rx01.jpg,Napa;Seclo;Rivotril
rx02.jpg,Maxpro;Alatrol
```

## Running

```bash
python -m rxreader.realworld
python -m rxreader.realworld --publish-failures   # only if every photo is already blurred
```

It writes the scores to `eval/results/realworld.json` and a short report to `eval/reports/realworld.md`. These contain numbers only, plus failure images if you asked for them.
