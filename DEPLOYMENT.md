# Deployment and Operations Guide

## Local demonstration

1. Create and activate `.venv`.
2. Install `requirements.txt`.
3. Copy `.env.example` values to the process environment.
4. Start the API:
   ```powershell
   python -m uvicorn api:app --host 127.0.0.1 --port 8000
   ```
5. Start Streamlit:
   ```powershell
   python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
   ```

## Environment controls

- `PLANT_DOCTOR_MODEL_PATH`: Override the legacy model path.
- `PLANT_DOCTOR_CONFIDENCE_THRESHOLD`: Uncertainty guard, default `0.80`.
- `PLANT_DOCTOR_PREDICT_RATE_LIMIT`: In-process `/predict` limit per IP per minute, default `30`.
- `PLANT_DOCTOR_ALLOWED_ORIGINS`: Comma-separated browser origins allowed by CORS.

The in-process rate limit does not provide distributed protection. A hosted deployment must enforce limits at a reverse proxy or gateway.

## Hosted deployment checklist

- Put secrets in the platform secret store.
- Use HTTPS and remove localhost CORS origins.
- Restrict request size at the API and edge proxy.
- Store model artifacts in approved immutable object storage.
- Use no image persistence unless the pilot has documented consent and retention rules.
- Monitor readiness, latency, upload failures, inference failures, and HTTP 429/500 rates.
- Keep model, code, data, and label-mapping versions in the release record.
- Deploy the model and advice content separately so agronomists can update wording without retraining.
- Test startup and rollback with a model download failure and with an incompatible output count.

## Readiness and rollback

- `/health` confirms process and model availability.
- `/readyz` confirms the required legacy model is ready.
- `/models` confirms the loaded model IDs and class lists.
- Roll back to the previous immutable model release and previous advice-content version if unsafe or repeatedly misleading results are observed.
