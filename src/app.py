from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Student Math Grade Predictor", layout="centered")

DATA_PATH = Path("data/student-mat.csv")
MODEL_PATH = Path("models/student_model.joblib")
DROP_COLS = ["G3", "G1", "G2"]


@st.cache_resource
def load_model(path: Path):
    try:
        return joblib.load(path)
    except Exception:
        from sklearn.compose import ColumnTransformer
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder

        df = pd.read_csv(DATA_PATH, sep=";")
        X = df.drop(columns=DROP_COLS)
        y = df["G3"]
        cat_cols = X.select_dtypes(include=["object", "string"]).columns.tolist()
        num_cols = [c for c in X.columns if c not in cat_cols]
        prep = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", "passthrough", num_cols),
        ])
        model = Pipeline([
            ("prep", prep),
            ("rf", RandomForestRegressor(random_state=42)),
        ])
        model.fit(X, y)
        return model


@st.cache_data
def load_template_df(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";")
    return df.drop(columns=DROP_COLS)


st.title("Student Math Grade Predictor")
st.caption("Predicts final math grade (G3 on a 0-20 scale) using a scikit-learn pipeline.")

if not MODEL_PATH.exists():
    st.error("Trained model not found at `models/student_model.joblib`. Run `python src/train.py` first.")
    st.stop()

model = load_model(MODEL_PATH)
template_df = load_template_df(DATA_PATH)

with st.form("student_form"):
    col1, col2 = st.columns(2)

    with col1:
        studytime = st.selectbox(
            "Weekly study time",
            options=[1, 2, 3, 4],
            index=1,
            format_func=lambda v: {
                1: "1: < 2 hours",
                2: "2: 2 to 5 hours",
                3: "3: 5 to 10 hours",
                4: "4: > 10 hours",
            }[v],
        )
        failures = st.number_input("Past class failures", min_value=0, max_value=4, value=0, step=1)
        absences = st.number_input("School absences", min_value=0, max_value=93, value=4, step=1)
        goout = st.slider("Going out with friends (1=low, 5=high)", min_value=1, max_value=5, value=3)

    with col2:
        higher = st.selectbox("Wants higher education?", options=["yes", "no"], index=0)
        internet = st.selectbox("Internet access at home?", options=["yes", "no"], index=0)
        freetime = st.slider("Free time after school (1=low, 5=high)", min_value=1, max_value=5, value=3)
        health = st.slider("Current health status (1=worst, 5=best)", min_value=1, max_value=5, value=3)

    submitted = st.form_submit_button("Predict Final Grade (G3)")

if submitted:
    input_row = {}
    for col in template_df.columns:
        if pd.api.types.is_numeric_dtype(template_df[col]):
            input_row[col] = template_df[col].median()
        else:
            input_row[col] = template_df[col].mode().iloc[0]

    input_row.update({
        "studytime": studytime,
        "failures": failures,
        "absences": absences,
        "goout": goout,
        "higher": higher,
        "internet": internet,
        "freetime": freetime,
        "health": health,
    })

    X_input = pd.DataFrame([input_row])[template_df.columns]
    pred = float(model.predict(X_input)[0])
    pred_clamped = max(0.0, min(20.0, pred))

    st.success(f"Predicted Final Grade (G3): **{pred_clamped:.1f} / 20**")
