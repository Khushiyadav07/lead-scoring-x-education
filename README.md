## X Education Lead Scoring

This project predicts lead-conversion probability from website activity and lead details.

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
