from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path("data/student-mat.csv")
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "student_model.joblib"

TARGET = "G3"
DROP_COLS = ["G3", "G1", "G2"]

df = pd.read_csv(DATA_PATH, sep=";")
X = df.drop(columns=DROP_COLS)
y = df[TARGET]

num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
cat_cols = X.select_dtypes(include=["object", "string"]).columns.tolist()

numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipe, num_cols),
    ("cat", categorical_pipe, cat_cols),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

candidates = {
    "Ridge": Ridge(alpha=1.0),
    "RandomForest": RandomForestRegressor(
        n_estimators=200, max_depth=8, random_state=42, n_jobs=-1
    ),
}

best_name = None
best_mae = float("inf")
best_pipeline = None

for name, estimator in candidates.items():
    pipe = Pipeline([
        ("prep", preprocessor),
        ("model", estimator),
    ])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = root_mean_squared_error(y_test, preds)
    print(f"{name:14s} -> MAE: {mae:.2f} | RMSE: {rmse:.2f}")
    if mae < best_mae:
        best_mae = mae
        best_name = name
        best_pipeline = pipe

MODEL_DIR.mkdir(exist_ok=True)
joblib.dump(best_pipeline, MODEL_PATH, compress=3)
print(f"Saved best model ({best_name}, MAE={best_mae:.2f}) to {MODEL_PATH}")