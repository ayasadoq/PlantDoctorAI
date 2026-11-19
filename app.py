import streamlit as st
import requests
from PIL import Image
import os

# ==========================================
# 1. CONFIGURATION DE LA PAGE
# ==========================================
st.set_page_config(
    page_title="Plant Doctor AI", 
    page_icon="🌿", 
    layout="wide" 
)

# ==========================================
# 2. CSS PERSONNALISÉ (THÈME : NATURE / VERT)
# ==========================================
# Nous injectons du CSS pour changer l'apparence par défaut de Streamlit
st.markdown("""
    <style>
    /* --- STYLES DU CONTENU PRINCIPAL --- */
    /* Fond vert très clair pour toute l'application */
    .stApp { background-color: #D5F5E3; }
    
    /* Les titres principaux en vert foncé */
    .main h1, .main h2, .main h3 { 
        color: #145A32; 
        font-family: 'Helvetica', sans-serif; 
    }
    
    /* --- STYLES DE LA BARRE LATÉRALE --- */
    /* Fond vert forêt */
    [data-testid="stSidebar"] { background-color: #1E5631; }
    
    /* Texte blanc forcé dans la barre latérale */
    [data-testid="stSidebar"] * {
        color: #ffffff !important;
    }
    
    /* --- STYLE DES BOUTONS --- */
    /* Bouton vert foncé avec texte blanc et bordure blanche */
    .stButton>button {
        background-color: #0B3D20 !important; 
        color: #ffffff !important;
        border: 2px solid #ffffff !important; 
        border-radius: 20px; 
        font-weight: bold;
        transition: all 0.3s; 
        width: 100%;
    }
    
    /* Effet au survol : fond blanc, texte vert */
    .stButton>button:hover {
        background-color: #ffffff !important;
        color: #0B3D20 !important;
        border: 2px solid #ffffff !important;
    }
    
    /* Carte de résultat (fond blanc avec coins arrondis) */
    .result-card {
        background-color: white; padding: 20px; border-radius: 15px;
    }
    </style>
""", unsafe_allow_html=True)

# ==========================================
# 3. CONSTANTES ET CONFIGURATION
# ==========================================
# Chemins des images locales (assurez-vous d'avoir ces fichiers ou le code utilisera les liens web de secours)
HAPPY_FARMER_LOCAL = "happy_farmer.png" 
SAD_FARMER_LOCAL = "sad_farmer.png"      

# URL de votre API locale (Backend FastAPI)
API_URL = "http://127.0.0.1:8000/predict"

# Images de secours en ligne (si les fichiers locaux n'existent pas)
FALLBACK_HAPPY_URL = "https://img.freepik.com/premium-photo/happy-smiling-male-farmer-worker-crop-picking-fresh-ripe-apples-orchard-garden-during-autumn-harvest-harvesting-time_194143-11991.jpg"
FALLBACK_SAD_URL = "https://cdn-icons-png.flaticon.com/512/4929/4929141.png" # Exemple générique

# ==========================================
# 4. INITIALISATION DE L'ÉTAT (SESSION STATE)
# ==========================================
# Permet de conserver les données entre les clics (rechargements de page)
if 'prediction_data' not in st.session_state:
    st.session_state.prediction_data = None
if 'uploaded_image' not in st.session_state:
    st.session_state.uploaded_image = None

# ==========================================
# 5. BARRE LATÉRALE (SIDEBAR)
# ==========================================
with st.sidebar:
    # A. Logo et Titre
    st.image("https://cdn-icons-png.flaticon.com/512/628/628283.png", width=120)
    st.markdown("<h1>Plant Doctor</h1>", unsafe_allow_html=True)
    
    # B. Bouton de réinitialisation
    st.write("")
    if st.button("🔄 Nouvelle Analyse"):
        # On vide la session et on recharge la page
        st.session_state.prediction_data = None
        st.session_state.uploaded_image = None
        st.rerun()
        
    st.markdown("---")
    
    # C. Informations Techniques
    st.subheader("🛠️ Stack Technique")
    st.markdown("""
    Ce projet utilise le Deep Learning pour classer les maladies des plantes.
    
    * **Modèle:** CNN (Réseau de Neurones Convolutif)
    * **Framework:** TensorFlow / Keras
    * **Backend:** FastAPI
    * **Frontend:** Streamlit
    """)
        
    st.markdown("---")
    
    # D. Guide Utilisateur
    with st.expander("ℹ️ Guide d'utilisation"):
        st.markdown("""
        1. **Téléchargez** une photo de feuille.
        2. **Analysez** avec l'IA.
        3. **Consultez** le diagnostic.
        """)
        
    # E. Cultures Supportées
    with st.expander("🌱 Cultures supportées"):
        st.markdown("""
        - 🍅 Tomate
        - 🥔 Pomme de terre
        - 🌽 Maïs
        - 🌶️ Poivron
        """)

    # F. Pied de page
    st.markdown("---")
    st.caption("© 2025 AI Agriculture Project\nVersion 1.0.0")

# ==========================================
# 6. VUE PRINCIPALE : LOGIQUE D'AFFICHAGE
# ==========================================

# CAS 1 : Aucune prédiction en mémoire -> Afficher l'écran d'accueil
if st.session_state.prediction_data is None:
    with st.container():
        col_text, col_img = st.columns([2, 1.5], gap="large")

        with col_text:
            st.title("🌿 Plant Doctor AI")
            st.markdown("### Protégez vos cultures grâce à l'IA")
            st.write("Téléchargez une photo de feuille. Notre IA l'analysera pour détecter les maladies.")
            
            # Widget d'upload
            uploaded_file = st.file_uploader("Glissez votre fichier ici", type=["jpg", "png", "jpeg"])
            
            if uploaded_file is not None:
                st.info("Image chargée avec succès !")
                
                # Bouton d'action
                if st.button('🔍 Lancer le Diagnostic', type="primary"):
                    with st.spinner('Envoi à l\'IA en cours... 📡'):
                        try:
                            # 1. Préparation de l'image pour affichage
                            image = Image.open(uploaded_file)
                            st.session_state.uploaded_image = image
                            
                            # 2. Préparation du fichier pour l'API
                            uploaded_file.seek(0) # Rembobiner le fichier
                            files = {"file": uploaded_file}
                            
                            # 3. Requête POST vers FastAPI
                            response = requests.post(API_URL, files=files)
                            
                            # 4. Traitement de la réponse
                            if response.status_code == 200:
                                st.session_state.prediction_data = response.json()
                                st.rerun() # Recharger pour afficher les résultats
                            else:
                                st.error(f"Erreur API: Code {response.status_code}")
                        except Exception as e:
                            st.error(f"Erreur de connexion : {e}")
                            st.warning("Assurez-vous que le serveur backend (FastAPI) est lancé.")

        with col_img:
            # Gestion de l'image du fermier (Local sinon URL)
            if os.path.exists(HAPPY_FARMER_LOCAL):
                 st.image(HAPPY_FARMER_LOCAL, width=400)
            else:
                 st.image(FALLBACK_HAPPY_URL, width=400)

# CAS 2 : Une prédiction existe -> Afficher le rapport
else:
    data = st.session_state.prediction_data
    plant_class = data.get('class', 'Inconnue') # .get pour éviter les crashs
    confidence = data.get('confidence', 0) * 100
    
    # Vérification si la plante est saine (mot clé "healthy")
    is_healthy = "healthy" in plant_class.lower()
    
    # Configuration dynamique (Couleurs et Images)
    if is_healthy:
        current_farmer_img = HAPPY_FARMER_LOCAL if os.path.exists(HAPPY_FARMER_LOCAL) else FALLBACK_HAPPY_URL
        status_color = "green"
        emoji = "✅"
    else:
        current_farmer_img = SAD_FARMER_LOCAL if os.path.exists(SAD_FARMER_LOCAL) else FALLBACK_SAD_URL
        status_color = "red"
        emoji = "⚠️"

    st.markdown(f"## {emoji} Rapport de Diagnostic")
    
    with st.container():
        # Début de la carte de résultat
        st.markdown("<div class='result-card'>", unsafe_allow_html=True)
        col_res_img, col_res_info = st.columns([1, 1.5], gap="large")
        
        # Colonne Gauche : Image de la feuille
        with col_res_img:
            if st.session_state.uploaded_image:
                st.image(st.session_state.uploaded_image, caption="Feuille Analysée", use_column_width=True)
        
        # Colonne Droite : Résultats
        with col_res_info:
            st.image(current_farmer_img, width=250)
            
            # Affichage de la classe détectée
            st.markdown(f"<h2 style='color: {status_color};'>{plant_class.upper()}</h2>", unsafe_allow_html=True)
            
            if is_healthy:
                st.success("La plante est saine ! Le fermier est content.")
                st.balloons()
            else:
                st.error("Maladie détectée ! Le fermier est inquiet.")
                st.write("**Action Suggérée :** Vérifiez l'irrigation et isolez la plante si nécessaire.")

            # Barre de confiance
            st.write(f"**Confiance IA :** {confidence:.2f}%")
            st.progress(int(confidence))
            
            st.markdown("---")
            
            # Bouton de retour
            if st.button("⬅️ Diagnostiquer une autre plante"):
                st.session_state.prediction_data = None
                st.session_state.uploaded_image = None
                st.rerun()
                
        st.markdown("</div>", unsafe_allow_html=True)