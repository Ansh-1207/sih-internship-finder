import os
import json
from fastapi import FastAPI, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import List
from dotenv import load_dotenv
from fastapi.middleware.cors import CORSMiddleware
from weasyprint import HTML
from fastapi.responses import Response
from fastapi.templating import Jinja2Templates
import traceback

# --- AI & ML Imports ---
import chromadb
from sentence_transformers import SentenceTransformer
import google.generativeai as genai

# --- Local Application Imports ---
from . import models, schemas
from .database import get_db

# ====================================================================
#                          INITIALIZATION
# ====================================================================

load_dotenv()
genai.configure(api_key=os.environ.get("GOOGLE_API_KEY"))

print("Initializing server: Loading AI models and ChromaDB client...")
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
llm_model = genai.GenerativeModel('gemini-1.5-flash-latest')

# This part only LOADS the existing database; it does not CREATE it.
CHROMA_DB_PATH = os.path.join(os.path.dirname(__file__), "..", "chroma_db_data")
try:
    chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    internship_collection = chroma_client.get_collection(name="internships")
    print("✅ ChromaDB 'internships' collection loaded successfully.")
except Exception as e:
    print(f"❌ FATAL ERROR: Could not load ChromaDB collection. Please run 'create_embeddings.py' first.")
    print(f"   Details: {e}")
    internship_collection = None

print("✅ AI Models and ChromaDB client loaded.")

# THIS IS THE CRUCIAL LINE THAT UVICORN NEEDS TO FIND.
app = FastAPI(title="AI Internship Recommendation Engine API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

templates = Jinja2Templates(directory=os.path.join(os.path.dirname(__file__), ".."))

# ====================================================================
#                           API ENDPOINTS
# ====================================================================

@app.get("/")
def read_root():
    return {"message": "Welcome to the AI Internship Recommendation API!"}

# --- Resume Generator Endpoint ---
@app.post("/resume/generate", tags=["Resume"])
def generate_resume_pdf(data: schemas.ResumeData):
    # This logic remains here, unchanged.
    try:
        # ... (Your existing, correct resume generation logic) ...
        prompt = (f"You are a top-tier professional resume writer...")
        response = llm_model.generate_content(prompt)
        json_response = response.text.strip().replace("```json", "").replace("```", "").strip()
        enhanced_content = json.loads(json_response)
        
        rendered_html = templates.get_template("resume_template.html").render(
            name=data.name, email=data.email, phone=data.phone,
            summary=enhanced_content.get('summary', ''),
            experience_html=enhanced_content.get('experience_html', ''),
            projects_html=enhanced_content.get('projects_html', ''),
            skills=data.skills
        )
        
        pdf_bytes = HTML(string=rendered_html).write_pdf()
        return Response(content=pdf_bytes, media_type="application/pdf", headers={"Content-Disposition": f"attachment; filename={data.name.replace(' ', '_')}_resume.pdf"})
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"An internal server error occurred during resume generation: {str(e)}")


# --- Internship Recommendation Endpoint ---
@app.post("/recommendations", response_model=List[schemas.Internship], tags=["Recommendations"])
async def get_recommendations(user_data: schemas.RecommendationRequest):
    if internship_collection is None:
        raise HTTPException(status_code=503, detail="Recommendation service is unavailable because the vector database is not loaded.")

    try:
        input_text = (
            f"Seeking an internship role in the field of {user_data.interests} "
            f"for a student majoring in {user_data.major}. "
            f"Key technical skills include {user_data.skills}."
        )
        user_vector = embedding_model.encode(input_text).tolist()
        results = internship_collection.query(query_embeddings=[user_vector], n_results=5)

        if not results or not results.get('ids') or not results['ids'][0]:
            return []

        final_recommendations = []
        ids, distances, metadatas = results['ids'][0], results['distances'][0], results['metadatas'][0]

        for i in range(len(ids)):
            final_recommendations.append({
                "id": int(ids[i]),
                "title": metadatas[i].get("title", ""),
                "company": metadatas[i].get("company", ""),
                "location": metadatas[i].get("location", ""),
                "description": metadatas[i].get("description", ""),
                "required_skills": metadatas[i].get("required_skills", ""),
                "match_percentage": max(0, (1 - distances[i]) * 100)
            })
        return final_recommendations
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"An error occurred in the recommendation engine: {str(e)}")

