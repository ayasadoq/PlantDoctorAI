# Plant Doctor AI

Plant Doctor AI is a plant-leaf disease classification demo. A Streamlit interface lets you upload a leaf image, sends it to a local FastAPI service, and displays the predicted class and confidence from a TensorFlow/Keras model.

The bundled model currently returns **23 classes** covering apple, corn, pepper, potato, and tomato leaves. This count was confirmed by loading the `.keras` file; it is not 73 classes. The original training folders are not in this workspace, so the exact class-index mapping still needs confirmation before production use. This is an experimental demo model, not a Morocco-validated diagnosis service.

## Project files

- `app.py` — Streamlit user interface.
- `api.py` — FastAPI prediction service.
- `my_plant_modelv3.keras` — trained model required by the API.
- `happy_farmer.png`, `sad_farmer.png` — local result illustrations.
- `plant_disease_(1).ipynb` — notebook used for model training.

## Requirements

- Python 3.9 or later
- The trained model file `my_plant_modelv3.keras` in the project directory

Install the app dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run locally

Open two terminals in the project directory. Start the API in the first terminal:

```powershell
python -m uvicorn api:app
```

Then start the Streamlit interface in the second terminal:

```powershell
python -m streamlit run app.py
```

Open the local URL printed by Streamlit in your browser. The interface sends prediction requests to `http://127.0.0.1:8000/predict`; keep the API running while using the app.

The API accepts JPEG/PNG uploads up to 10 MB and has `/health`, `/readyz`, and `/models` endpoints. `/health` reports that the service process is responding; `/readyz` reports whether the required model loaded. The response includes a model ID and disclaimer. Its score is not calibrated, so do not treat it as the probability that the result is correct. The interface does not recommend spraying or removing plants. The upload screen previews the selected image and gives basic framing guidance; users can replace the file before analysis.
Prediction responses include an `uncertain` flag. It is enabled by a conservative `0.80` default guard (configurable with `PLANT_DOCTOR_CONFIDENCE_THRESHOLD`) and is not a calibrated reliability estimate. The UI asks users to replace unclear photos or seek local expert help instead of acting on uncertain results.

See [`MODEL_CARD.md`](MODEL_CARD.md), [`DEPLOYMENT.md`](DEPLOYMENT.md), and [`INCIDENT_RESPONSE.md`](INCIDENT_RESPONSE.md) for model limits, local/hosted operation, and incident handling.

When `artifacts/morocco-citrus-visual-v1/best.keras` is present locally, the app offers it as an explicitly labeled research preview. It was trained on a small Morocco dataset and has not been validated for farmer decisions. Large artifacts are Git-ignored, so a deployment must arrange model storage separately before this option will be available there.

## Using the training notebook

The original notebook documents the model-training workflow and uses Google Colab/Google Drive paths. Large image archives stay out of source control; this workspace has a separate Morocco citrus dataset in `data/raw/` and its provenance in `data/SOURCES.md`.

## Train the experimental Morocco citrus model

This is a separate four-category baseline. It does not replace the model used by the current app. From this project folder, run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-training.txt
python scripts/prepare_citrus_dataset.py
python scripts/train_citrus_model.py
```

The trainer uses photos from the same tree in only one split. It saves the model and evaluation report under `artifacts/morocco-citrus-visual-v1/`. The report is an early research baseline from a small orchard dataset, not proof of farm-wide accuracy.

## Dataset sources

The project tracks public dataset provenance and a Morocco citrus data audit under [`data/`](data/). The proposed first product scope is recorded in [`PRODUCT_SCOPE.md`](PRODUCT_SCOPE.md). See [`data/SOURCES.md`](data/SOURCES.md) and [`data/label_mapping.md`](data/label_mapping.md) for dataset sources, licenses, and candidate label matches.

## Notes

- Upload a JPG, JPEG, or PNG leaf image.
- Predictions are visual estimates, not confirmed diagnoses or professional agricultural advice.
- The API loads the model at startup, so the first start may take a little while.
