# Student Math Grade Predictor

Interactive Streamlit web application that predicts final math grades (`G3` on a `0–20` scale) from the UCI Student Performance dataset (`data/student-mat.csv`).

## Architecture & Stability
- **Cached in-app pipeline training:** `src/app.py` builds and fits a `scikit-learn` `ColumnTransformer` + `RandomForestRegressor` pipeline on startup inside `@st.cache_resource`, avoiding `joblib`/`pickle` version-mismatch crashes across cloud Python or `scikit-learn` upgrades.
- **Dataset-backed defaults:** Uses `data/student-mat.csv` (excluding `G1`, `G2`, and `G3`) to populate medians/modes for non-form features while exposing key study, failure, absence, social, and lifestyle inputs in a two-column form.

## Limitations & Next Steps
- **Startup training overhead:** Fitting the `RandomForestRegressor` pipeline in-memory on startup avoids pickle/version crashes, but cold starts take longer as the dataset grows.
- **Imputed feature defaults:** Only 8 inputs are exposed in the UI; remaining columns fall back to dataset medians or modes, which can flatten predictions for edge-case profiles.
- **Target & leakage scope:** `G1` and `G2` are dropped to avoid interim-grade leakage, though predictions remain bounded to the UCI `student-mat.csv` distribution and clamped to `0.0–20.0`.
- **Next steps:** Add cross-validation metrics (RMSE/MAE/R²) and a model comparison check in `src/train.py`, log feature-importance summaries, and add basic input-validation tests.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run src/app.py

