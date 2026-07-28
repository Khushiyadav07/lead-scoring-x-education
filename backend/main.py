"""FastAPI service for X Education lead-conversion predictions."""

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR.parent / "models"
DB_PATH = BASE_DIR / "leads.db"

PIPELINE_PATH = MODEL_DIR / "lead_scoring_pipeline.pkl"
LEGACY_MODEL_PATH = MODEL_DIR / "lead_scoring_model.pkl"

app = FastAPI(
    title="X Education Lead Scoring API",
    description="Predict lead-conversion probability and retain recent predictions.",
    version="2.0.0",
)


class LeadData(BaseModel):
    TotalVisits: float = Field(ge=0, description="Number of website visits")
    Total_Time_Spent_on_Website: float = Field(ge=0, description="Time spent on the website")
    Page_Views_Per_Visit: float = Field(ge=0, description="Average page views per visit")
    Lead_Origin: str = Field(min_length=1)
    Lead_Source: str = Field(min_length=1)
    Do_Not_Email: str = Field(min_length=1)
    Last_Activity: str = Field(min_length=1)
    Specialization: str = Field(min_length=1)
    What_is_your_current_occupation: str = Field(min_length=1)


def init_db() -> None:
    with closing(sqlite3.connect(DB_PATH)) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                lead_score INTEGER NOT NULL,
                probability REAL NOT NULL,
                is_hot_lead INTEGER NOT NULL,
                input_data TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def load_artifacts() -> tuple[Any, float, bool]:
    """Load the single deployable pipeline; retain legacy compatibility temporarily."""
    if PIPELINE_PATH.exists():
        pipeline = joblib.load(PIPELINE_PATH)
        metadata_path = MODEL_DIR / "model_metadata.json"
        cutoff = 0.5
        if metadata_path.exists():
            cutoff = float(json.loads(metadata_path.read_text(encoding="utf-8")).get("optimal_cutoff", cutoff))
        return pipeline, cutoff, False

    # Existing artifacts are supported until `src/train_model.py` is run once.
    model = joblib.load(LEGACY_MODEL_PATH)
    scaler = joblib.load(MODEL_DIR / "scaler.pkl")
    features = joblib.load(MODEL_DIR / "selected_features.pkl")
    cutoff = float(joblib.load(MODEL_DIR / "optimal_cutoff.pkl"))
    return (model, scaler, features), cutoff, True


ARTIFACT, OPTIMAL_CUTOFF, USING_LEGACY_ARTIFACTS = load_artifacts()
init_db()


def legacy_preprocess(data: dict[str, Any]) -> pd.DataFrame:
    model, scaler, selected_features = ARTIFACT
    del model
    frame = to_training_columns(data)
    numerical = ["TotalVisits", "Total Time Spent on Website", "Page Views Per Visit"]
    frame = pd.get_dummies(frame)
    frame = frame.reindex(columns=selected_features, fill_value=0)
    frame[numerical] = scaler.transform(frame[numerical])
    return frame


def to_training_columns(data: dict[str, Any]) -> pd.DataFrame:
    """Translate public JSON field names to the column labels used in training."""
    return pd.DataFrame([data]).rename(
        columns={
            "Total_Time_Spent_on_Website": "Total Time Spent on Website",
            "Page_Views_Per_Visit": "Page Views Per Visit",
            "Lead_Origin": "Lead Origin",
            "Lead_Source": "Lead Source",
            "Do_Not_Email": "Do Not Email",
            "Last_Activity": "Last Activity",
            "What_is_your_current_occupation": "What is your current occupation",
        }
    )


def predict_probability(data: dict[str, Any]) -> float:
    if USING_LEGACY_ARTIFACTS:
        model = ARTIFACT[0]
        return float(model.predict_proba(legacy_preprocess(data))[0, 1])
    return float(ARTIFACT.predict_proba(to_training_columns(data))[0, 1])


@app.get("/", tags=["service"])
def home() -> dict[str, Any]:
    return {
        "message": "X Education Lead Scoring API is running.",
        "docs": "/docs",
        "model_artifact": "legacy" if USING_LEGACY_ARTIFACTS else "pipeline",
    }


@app.get("/health", tags=["service"])
def health() -> dict[str, Any]:
    return {"status": "ok", "model_loaded": True, "optimal_cutoff": OPTIMAL_CUTOFF}


@app.post("/predict", tags=["predictions"])
def predict_lead_score(lead: LeadData) -> dict[str, Any]:
    try:
        input_data = lead.dict()
        probability = predict_probability(input_data)
        lead_score = int(round(probability * 100))
        is_hot_lead = probability >= OPTIMAL_CUTOFF
        created_at = datetime.now(timezone.utc).isoformat()

        with closing(sqlite3.connect(DB_PATH)) as conn:
            conn.execute(
                """INSERT INTO predictions
                (lead_score, probability, is_hot_lead, input_data, created_at)
                VALUES (?, ?, ?, ?, ?)""",
                (lead_score, probability, int(is_hot_lead), json.dumps(input_data), created_at),
            )
            conn.commit()

        return {
            "lead_score": lead_score,
            "conversion_probability": round(probability, 4),
            "is_hot_lead": is_hot_lead,
            "message": "Hot Lead - High chance of conversion" if is_hot_lead else "Cold Lead - Low chance of conversion",
        }
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=f"Unable to preprocess input: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Prediction failed.") from exc


@app.get("/history", tags=["predictions"])
def get_history(limit: int = Query(default=20, ge=1, le=100)) -> list[dict[str, Any]]:
    with closing(sqlite3.connect(DB_PATH)) as conn:
        rows = pd.read_sql_query(
            "SELECT * FROM predictions ORDER BY id DESC LIMIT ?", conn, params=(limit,)
        )
    return rows.to_dict(orient="records")
