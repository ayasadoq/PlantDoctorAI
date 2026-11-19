# Plant Doctor AI

Plant Doctor AI is a plant-leaf disease classification demo. A Streamlit interface lets you upload a leaf image, sends it to a local FastAPI service, and displays the predicted class and confidence from a TensorFlow/Keras model.

The model predicts among 23 classes covering apple, corn, pepper, potato, and tomato diseases and healthy leaves.

## Project files

- `app.py` — Streamlit user interface.
- `api.py` — FastAPI prediction service.
- `my_plant_modelv3.keras` — trained model required by the API.
- `happy_farmer.png`, `sad_farmer.png` — local result illustrations.
- `plant_disease_(1).ipynb` — notebook used for model training.

## Requirements

- Python 3.9 or later
- The trained model file `my_plant_modelv3.keras` in the project directory

Install the Python dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install streamlit requests pillow fastapi uvicorn tensorflow numpy python-multipart
```

## Run locally

Open two terminals in the project directory. Start the API in the first terminal:

```powershell
python -m uvicorn api:app --reload
```

Then start the Streamlit interface in the second terminal:

```powershell
python -m streamlit run app.py
```

Open the local URL printed by Streamlit in your browser. The interface sends prediction requests to `http://127.0.0.1:8000/predict`; keep the API running while using the app.

## Using the training notebook

The notebook documents the model-training workflow and uses Google Colab/Google Drive paths for its dataset. The included trained model is used when running the app; the dataset is not included in this project.

## Notes

- Upload a JPG, JPEG, or PNG leaf image.
- Predictions are model estimates, not professional agricultural advice.
- The API loads the model at startup, so the first start may take a little while.
