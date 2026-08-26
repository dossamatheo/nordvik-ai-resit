import streamlit as st
import requests
from PIL import Image

st.set_page_config(page_title="Nordvik QA", page_icon="🧗")

st.title("Nordvik Outdoor - QA Inspection")
st.write("Outil d'inspection visuelle des mousquetons propulsé par l'IA.")

uploaded_file = st.file_uploader("Chargez une image d'équipement", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Image à inspecter", width=300)
    
    if st.button("Lancer l'inspection automatique"):
        with st.spinner("Analyse par l'IA en cours..."):
            img_bytes = uploaded_file.getvalue()
            files = {"file": (uploaded_file.name, img_bytes, uploaded_file.type)}
            
            try:
                # Appel à ton API FastAPI locale
                response = requests.post("http://127.0.0.1:8000/predict", files=files)
                result = response.json()
                
                st.subheader("Résultat de l'analyse :")
                if result['prediction'] == 'defective':
                    st.error(f"⚠️ DÉFAUT DÉTECTÉ (Confiance : {result['confidence']}%)")
                    st.warning("Action requise : Écarter ce mousqueton du stock.")
                else:
                    st.success(f"✅ PIÈCE CONFORME (Confiance : {result['confidence']}%)")
                    
            except requests.exceptions.ConnectionError:
                st.error("Erreur : L'API FastAPI ne semble pas être lancée sur le port 8000.")