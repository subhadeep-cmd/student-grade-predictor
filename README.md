# Student Math Grade Predictor

Interactive Streamlit web application that predicts final math grades (`G3` on a `0–20` scale) from the UCI Student Performance dataset (`data/student-mat.csv`).

## Architecture & Stability
- **Cached in-app pipeline training:** `src/app.py` builds and fits a `scikit-learn` `ColumnTransformer` + `RandomForestRegressor` pipeline on startup inside `@st.cache_resource`, avoiding `joblib`/`pickle` version-mismatch crashes across cloud Python or `scikit-learn` upgrades.
- **Dataset-backed defaults:** Uses `data/student-mat.csv` (excluding `G1`, `G2`, and `G3`) to populate medians/modes for non-form features while exposing key study, failure, absence, social, and lifestyle inputs in a two-column form.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run src/app.py
