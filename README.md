# Global Watchlist Matcher

A demo Streamlit app that screens a customer name against a mock sanctions watchlist using a three-tiered matching engine:

- Level 1: String similarity (RapidFuzz) ✅
- Level 2: Phonetic matching (Jellyfish, Double Metaphone) ✅
- Level 3: Semantic embeddings (Sentence-Transformers) ✅

## Files
- `app.py` — Streamlit application UI
- `engine.py` — Matching engine (string, phonetic, semantic)
- `data_loader.py` — Watchlist loader and review persistence
- `data/sanctions_list.csv` — Mock watchlist (50-100 entries)
- `data/reviews.csv` — Manual reviews recorded by investigators
- `requirements.txt` — Required packages

## Quick start
1. Create a virtual environment (recommended):
   - python -m venv .venv
   - source .venv/bin/activate
2. Install dependencies:
   - pip install -r requirements.txt
3. Run the app:
   - streamlit run app.py

Note: The `sentence-transformers` model will download the first time it is used. This may take a minute.

## How to use
- Enter the customer's full name (and optional DOB) and click **Run Match**.
- Adjust the **Sensitivity Threshold** slider (sidebar) to control when matches are shown.
- For any match, open **Match Evidence** to see why it was flagged.
- Investigators can mark matches as **True Positive** / **False Positive**; these are saved to `data/reviews.csv` and visible via the Compliance Dashboard.

## Disclaimer
This demo is for educational/testing purposes only and is not ready for production use without additional validation, logging, auditing, and secure storage.
