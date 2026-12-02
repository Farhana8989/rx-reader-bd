---
title: Rx Reader BD
emoji: 💊
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 5.50.0
app_file: app.py
pinned: false
license: mit
short_description: Read handwritten prescriptions and flag drug interactions
---

# Rx Reader BD

Upload a photo of a handwritten prescription from Bangladesh. The app reads each medicine name, matches it to a real Bangladeshi brand, says when it isn't sure, and checks the medicines for dangerous interactions.

**Research demo, not medical advice.** Always confirm medicines and interactions with a doctor or pharmacist.

Code, data sources and results: https://github.com/Farhana8989/rx-reader-bd

## Space settings

| Setting | Value |
| --- | --- |
| `RX_MODEL` (variable) | Hugging Face id of the fine-tuned TrOCR model, e.g. `<your-username>/trocr-rx-bd`. Without it the app uses the base `microsoft/trocr-base-handwritten`, which is less accurate on prescriptions. |
| `RX_SECOND_READER` (variable, optional) | `claude` to double-check unsure words with Claude Haiku 5.5 |
| `ANTHROPIC_API_KEY` (secret, optional) | Needed only when `RX_SECOND_READER=claude`; billed per call |

To show calibrated confidence percentages, copy `eval/results/confidence_synth_real.json` from the GitHub repo (after the GPU run) into this Space at the same path.
