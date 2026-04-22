from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
import base64
import os

load_dotenv()

# Importations Langchain
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage

app = FastAPI(title="AdVision API", version="1.0")

# Configuration CORS pour autoriser les requêtes de votre frontend React
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # La petite étoile magique qui autorise tout en mode local
    allow_credentials=False, # <-- IMPORTANT : on le passe à False !
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialisation du modèle de vision (assurez-vous d'avoir GOOGLE_API_KEY dans vos variables d'environnement)
# Vous pouvez facilement changer pour un autre modèle supporté par Langchain
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.7)

@app.post("/analyze-ad")
async def analyze_ad_image(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Le fichier doit être une image.")

    try:
        # 1. Lecture et conversion de l'image en Base64
        image_bytes = await file.read()
        image_base64 = base64.b64encode(image_bytes).decode("utf-8")
        
        # 2. Construction du prompt orienté Marketing
        system_instructions = """
        Tu es un expert en marketing digital de haut niveau. Analyse l'image publicitaire fournie et renvoie une analyse structurée en JSON contenant :
        1. "audience_cible" : Une description courte de la cible idéale pour ce visuel.
        2. "palette_couleurs" : Les 3 couleurs dominantes (en format Hexadécimal).
        3. "accroches_afrique_francophone" : 3 propositions de textes d'accroche (copywriting) percutants et adaptés aux PME ciblant le marché d'Afrique francophone.
        
        Ne renvoie QUE le JSON valide, sans formatage markdown autour.
        """

        # 3. Préparation du message multimodal pour Langchain
        message = HumanMessage(
            content=[
                {"type": "text", "text": system_instructions},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{file.content_type};base64,{image_base64}"}
                }
            ]
        )

        # 4. Appel au modèle via Langchain
        response = llm.invoke([message])
        
        # 5. Renvoi du résultat brut (qui sera du JSON grâce à notre prompt)
        return {"status": "success", "data": response.content}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur lors de l'analyse : {str(e)}")

# Pour lancer le serveur en local : uvicorn main:app --reload