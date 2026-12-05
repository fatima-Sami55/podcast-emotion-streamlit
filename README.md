# Urdu Podcast Emotion & Trend Analyzer (Streamlit App)

Lightweight CPU inference app for Task 5 of the Deep Learning Course Project.
This repository contains only application code and trained model weights (no dataset CSVs, audio clips, or labels).

## Setup

1. Copy the exported model files from your Phase 2 Colab output (`streamlit_bundle/`) into `model/`:
   - `model/config.json`
   - `model/emotion_model.pt`
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run locally:
   ```bash
   streamlit run app.py
   ```

## Deploying to Streamlit Community Cloud

1. Push this `streamlit_app/` folder (including `model/config.json` and `model/emotion_model.pt`, with zero `.csv` data files) to a public GitHub repository.
2. Open [share.streamlit.io](https://share.streamlit.io), select the repository and `app.py`, and deploy.
3. Upload a held-out episode CSV (with at least `start_s` and `transcript`) to test the live app.
