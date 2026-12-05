# Student Math Grade Predictor

End-to-end Machine Learning web app that predicts final student math grades (**G3**, 0–20 scale) using a `scikit-learn` Random Forest pipeline and an interactive Streamlit interface.

**Live App:** https://student-grade-predictor-lhymubafxrpr7fapphqh79.streamlit.app

## Features & Stack
- **Model:** Random Forest Regressor (`scikit-learn`) serialized with `joblib`
- **Dataset:** UCI Student Performance (`data/student-mat.csv`)
- **Frontend:** Interactive web UI built with `streamlit` and `pandas`

## Run Locally
```bash
pip install -r requirements.txt
streamlit run src/app.py
