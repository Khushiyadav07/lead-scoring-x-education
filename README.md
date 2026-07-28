# 🎓 X Education Lead Scoring & Prioritisation System

An end-to-end Machine Learning application that predicts the likelihood of lead conversion and helps sales teams prioritise high-potential leads.

## 🔗 Live Demo

**Live Application:**  
https://lead-scoring-x-education-beu5iqq5ubsrimj48heuzu.streamlit.app/

**Backend API:**  
https://lead-scoring-x-education.onrender.com

---

## 📌 Project Overview

X Education generates a large number of leads through different online channels. However, only a portion of these leads convert into paying customers.

The sales team may spend valuable time treating all leads equally, including leads with a low probability of conversion.

This project addresses the problem by building a data-driven Lead Scoring System that:

- Predicts the probability of lead conversion
- Generates a lead score from 0 to 100
- Identifies high-priority leads
- Helps sales teams focus on promising prospects
- Stores previous predictions for future analysis
- Provides a dashboard for lead prioritisation and business insights

---

## 🎯 Project Objectives

The main objectives of this project are:

1. Analyse historical lead data.
2. Preprocess and clean the dataset.
3. Train a Machine Learning classification model.
4. Predict the likelihood of lead conversion.
5. Convert prediction probability into an interpretable lead score.
6. Categorise leads based on priority.
7. Store prediction history.
8. Provide analytics and lead prioritisation insights.
9. Deploy the application as a web-based solution.

---

## 🏗️ System Architecture

```text
                Historical Lead Data
                         │
                         ▼
                 Data Preprocessing
                         │
                         ▼
                  Feature Engineering
                         │
                         ▼
                   ML Model Training
                         │
                         ▼
                Trained ML Model
                         │
                         ▼
        ┌────────────────────────────────┐
        │        FastAPI Backend          │
        │                                │
        │  Receive Lead Information      │
        │  Generate Prediction           │
        │  Calculate Probability         │
        │  Generate Lead Score           │
        └───────────────┬────────────────┘
                        │
                        ▼
               SQLite Prediction DB
                        │
                        ▼
        ┌────────────────────────────────┐
        │       Streamlit Frontend       │
        │                                │
        │  🔮 Predict Lead               │
        │  📋 Prediction History         │
        │  📊 Analytics Dashboard        │
        └────────────────────────────────┘


### Train the deployable model

```powershell
.\venv\Scripts\python.exe src\train_model.py
```

This creates `models/lead_scoring_pipeline.pkl` and `models/model_metadata.json`. The single pipeline contains imputation, scaling, one-hot encoding, feature selection, and the classifier, so API preprocessing stays aligned with training.

### Run the API

```powershell
.\venv\Scripts\uvicorn.exe backend.main:app --reload
```

Open `http://127.0.0.1:8000/docs` for interactive API documentation. The API also provides `GET /health` and `GET /history?limit=20`.

