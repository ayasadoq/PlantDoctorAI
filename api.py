# ==============================================================================
# FICHIER : app.py
# DESCRIPTION : Ce fichier est le "cerveau" (Backend). Il reçoit les images,
#               les prépare, et demande au modèle IA de faire une prédiction.
# ==============================================================================

# 1. IMPORTATIONS DES BIBLIOTHÈQUES
# ------------------------------------------------------------------------------
from fastapi import FastAPI, File, UploadFile  # Framework pour créer l'API rapide
import tensorflow as tf                        # Pour charger et utiliser le modèle .keras
import numpy as np                             # Pour manipuler les tableaux de nombres (matrices)
from PIL import Image                          # (Pillow) Pour ouvrir et modifier les images
import io                                      # Pour gérer les flux de données (bytes) en mémoire

# 2. CONFIGURATION ET CHARGEMENT DU MODÈLE
# ------------------------------------------------------------------------------
# Création de l'application FastAPI
app = FastAPI()

# Définition de la taille de l'image attendue par le modèle (doit être identique à l'entraînement)
IMAGE_SIZE = 224

# CHARGEMENT DU MODÈLE (Cerveau)
# Nous chargeons le modèle ICI (au niveau global) et non dans la fonction predict.
# Pourquoi ? Pour qu'il ne soit chargé qu'une seule fois au démarrage du serveur.
# Si on le mettait dans la fonction, il se rechargerait à chaque clic (très lent).
print("Chargement du modèle d'IA en cours...")
try:
    # Assurez-vous que ce fichier est bien dans le même dossier que app.py
    model = tf.keras.models.load_model('my_plant_modelv3.keras')
    print("✅ Modèle chargé avec succès !")
except Exception as e:
    print(f"❌ Erreur lors du chargement du modèle : {e}")

# LISTE DES CLASSES (Étiquettes)
# Le modèle sort un tableau de probabilités (ex: [0.1, 0.8, 0.1]).
# Cette liste sert à dire : l'index 0 correspond à "Pomme malade", l'index 1 à "Pomme saine", etc.
# L'ordre doit être STRICTEMENT le même que celui des dossiers d'entraînement.
CLASS_NAMES = ['Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy', 'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 'Corn_(maize)___Common_rust_', 'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy', 'Pepper__bell___Bacterial_spot', 'Pepper__bell___healthy', 'Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy', 'Tomato_Bacterial_spot', 'Tomato_Early_blight', 'Tomato_Late_blight', 'Tomato_Leaf_Mold', 'Tomato_Septoria_leaf_spot', 'Tomato_Spider_mites_Two_spotted_spider_mite', 'Tomato__Target_Spot', 'Tomato__Tomato_YellowLeaf__Curl_Virus', 'Tomato__Tomato_mosaic_virus', 'Tomato_healthy']

# 3. DÉFINITION DES ROUTES (Les points d'accès)
# ------------------------------------------------------------------------------

@app.get("/")
def home():
    """
    Route de vérification (Health Check).
    Permet de savoir si le serveur est en ligne.
    URL : http://localhost:8000/
    """
    return {"message": "Bienvenue sur l'API Plant Doctor ! Le serveur est en ligne 🟢"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Route principale de prédiction.
    1. Reçoit l'image.
    2. La transforme pour l'IA.
    3. Renvoie le diagnostic.
    """
    
    # ÉTAPE A : Lecture du fichier envoyé par l'utilisateur
    # -------------------------------------------------------
    image_bytes = await file.read() # Lit les données brutes (0 et 1)
    
    # Ouvre l'image avec PIL à partir des données brutes
    image = Image.open(io.BytesIO(image_bytes))

    # ÉTAPE B : Prétraitement (Mettre l'image au format compris par l'IA)
    # -------------------------------------------------------
    
    # 1. Redimensionnement : Le modèle connait uniquement le 224x224.
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE))
    
    # 2. Conversion RGB : Si l'utilisateur envoie une image PNG (RGBA) ou Grise (L),
    # on force la conversion en 3 canaux couleurs (Rouge, Vert, Bleu).
    # Sinon, la forme du tableau serait incorrecte (ex: 224,224,4 au lieu de 224,224,3).
    if image.mode != "RGB":
        image = image.convert("RGB")
    
    # 3. Transformation en tableau mathématique (Numpy Array)
    img_array = np.array(image)
    
    # 4. Création du lot (Batching) :
    # Keras attend un lot d'images, même s'il n'y en a qu'une seule.
    # On passe de la forme (224, 224, 3) à (1, 224, 224, 3).
    img_batch = np.expand_dims(img_array, axis=0)

    # ÉTAPE C : Prédiction (Inférence)
    # -------------------------------------------------------
    # Le modèle retourne un tableau de probabilités pour les 23 classes
    predictions = model.predict(img_batch)
    
    # On récupère l'index (la position) de la probabilité la plus élevée
    predicted_index = np.argmax(predictions[0])
    
    # On récupère la valeur de cette confiance (ex: 0.98 pour 98%)
    confidence = np.max(predictions[0])

    # ÉTAPE D : Résultat final
    # -------------------------------------------------------
    # On traduit l'index (chiffre) en nom de maladie (texte) grâce à notre liste
    predicted_class = CLASS_NAMES[predicted_index]

    # On renvoie la réponse au format JSON (lisible par Streamlit)
    return {
        "class": predicted_class,          # Nom de la maladie
        "confidence": float(confidence)    # Certitude de l'IA (entre 0 et 1)
    }

# ==============================================================================
# COMMENT LANCER CE FICHIER ?
# Ouvrez un terminal dans le dossier et tapez :
# uvicorn app:app --reload
# ==============================================================================