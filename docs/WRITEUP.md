# Reading handwritten prescriptions in Bangladesh, safely

*Farhana Akter · Rx Reader BD · [code](https://github.com/Farhana8989/rx-reader-bd)*

In Bangladesh most prescriptions are still handwritten, and many are hard to read, for patients and sometimes for pharmacists. A misread medicine name can mean the wrong drug. Patients rarely know whether two medicines on the same prescription interact badly.

Rx Reader BD takes a phone photo of a prescription, reads each medicine name, matches it to a real Bangladeshi brand, and checks the medicines against a database of drug–drug interactions. It is built around one rule: **a wrong answer is worse than no answer.** When it isn't sure, it says so.

> Research demo, not medical advice.

## The pipeline

```
photo → clean up → find words → read (TrOCR, top-5) → match to ~13,900 brands
      → calibrated confidence → second reader if unsure → interaction check
```

## What I found in the data

I combined four public datasets: two of handwritten medicine words (about 10,000 crops), a table of 21,714 medicines sold in Bangladesh, and DDInter's drug–drug interactions.

- **Most real test words are new.** In RxHandBD, 262 of the 449 test words never appear in the training data. A model that picks from a fixed list of words cannot read them, so I chose a model that reads letters (TrOCR) and then matches the result against every brand sold in Bangladesh.
- **The interaction data was 40% incomplete as downloaded.** DDInter's download page links 9 of its 14 files. I found the other five (heart, anti-infective and nervous-system drugs among them), which raised the data from 170,221 to 234,981 drug pairs.
- **Names don't line up across databases.** Only 34% of Bangladeshi generic names matched DDInter exactly: "Paracetamol" is "Acetaminophen" there, and salt words like "hydrochloride" break matches. After cleaning, 83.7% of drug products link fully. Most of the rest are drugs DDInter doesn't list at all, such as domperidone, etoricoxib and gliclazide, which are common in Bangladesh but not sold in the US.

## Safety decisions

- **Fuzzy matching that can't change the meaning.** My first version matched "vitamine C" to *vitamin E*, and insulin to *inulin*. The fuzzy matcher now refuses near-misses that change a short word or a code, and tests guard those cases.
- **"Unavailable" is not "safe."** When an ingredient isn't in DDInter, the app says *interaction data unavailable*, never *no interactions*.
- **No silent guesses.** Every word gets a calibrated probability of being right. Below the threshold, the app asks a second reader (a vision-language model), but trusts it only if it agrees with one of the OCR's own candidates, so it can never introduce a new medicine. Otherwise the word is shown as *not sure*.
- **Interactions only between medicines it is sure about.**
- **A fixed safety test:** 20 well-known dangerous combinations, such as warfarin + aspirin and sildenafil + nitroglycerin, written the way Bangladeshi labels name them. All 20 are caught as Major.

## Results so far

| Stage | Result |
| --- | --- |
| CNN baseline, EfficientNet-B0, 78 brands (laptop CPU, 93 min) | 89.6% test accuracy, 96.2% top-5 |
| Drug database linked to DDInter | 83.7% of drug products fully linked |
| Dangerous-pair safety test | 20 / 20 caught as Major |
| Drug matcher on simulated OCR errors | 35.6% → 86.8% brand accuracy |
| Confidence on simulated OCR errors | 51% of words accepted at 96.6% accuracy |
| TrOCR fine-tuned, real OCR output, real calibration | *pending the GPU run* |
| 30–50 real prescriptions | *pending collection* |

The baseline dropped from 97.2% on validation to 89.6% on test, which suggests the test handwriting differs from the training handwriting. Its hardest cases are look-alike brands such as Dinafex and Disopan.

## What I'd do next

- Fine-tune on more real handwriting, especially Bangla-script medicine names.
- Compare the OpenCV word detector with a learned one (PaddleOCR) on full prescription pages.
- Add drugs that DDInter lacks from another interaction source, with a clinician reviewing them.
- Test with pharmacists, not just on datasets.

## Data and licences

Doctor's Handwritten Prescription BD (ODbL v1.0), RxHandBD (Mendeley Data), Medicine-Dataset-of-Bangladesh (MIT), DDInter (CC BY-NC-SA 4.0, non-commercial), and Google Fonts handwriting fonts (OFL / Apache 2.0). The code is MIT-licensed.
