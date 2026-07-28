"""Reproducibly train and save the lead-scoring pipeline.

Run from the repository root:
    python src/train_model.py
"""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, precision_recall_curve, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "leads_cleaned.csv"
MODEL_DIR = ROOT / "models"
TARGET = "Converted"
RANDOM_STATE = 42

# These inputs are the public API contract, making training and serving consistent.
FEATURES = [
    "TotalVisits", "Total Time Spent on Website", "Page Views Per Visit",
    "Lead Origin", "Lead Source", "Do Not Email", "Last Activity",
    "Specialization", "What is your current occupation",
]


def choose_cutoff(y_true: pd.Series, probabilities: object) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    # thresholds has one fewer item than precision/recall.
    return float(thresholds[f1[:-1].argmax()])


def main() -> None:
    frame = pd.read_csv(DATA_PATH)
    missing = sorted(set(FEATURES + [TARGET]) - set(frame.columns))
    if missing:
        raise ValueError(f"Training data is missing required columns: {missing}")

    X, y = frame[FEATURES].copy(), frame[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    numerical = X.select_dtypes(include="number").columns.tolist()
    categorical = [column for column in FEATURES if column not in numerical]
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numerical),
            ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
        ]
    )
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("feature_selection", SelectFromModel(LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE))),
            ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)),
        ]
    )
    pipeline.fit(X_train, y_train)
    probabilities = pipeline.predict_proba(X_test)[:, 1]
    cutoff = choose_cutoff(y_test, probabilities)
    predictions = (probabilities >= cutoff).astype(int)

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODEL_DIR / "lead_scoring_pipeline.pkl")
    metadata = {
        "model_type": "LogisticRegression pipeline with SelectFromModel",
        "features": FEATURES,
        "optimal_cutoff": cutoff,
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "classification_report": classification_report(y_test, predictions, output_dict=True),
        "random_state": RANDOM_STATE,
    }
    (MODEL_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved pipeline to {MODEL_DIR / 'lead_scoring_pipeline.pkl'}")
    print(f"Test ROC-AUC: {metadata['roc_auc']:.4f}; cutoff: {cutoff:.4f}")


if __name__ == "__main__":
    main()
