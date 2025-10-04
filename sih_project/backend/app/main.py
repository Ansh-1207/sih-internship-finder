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
import time

# --- AI & ML Imports ---
import chromadb
from sentence_transformers import SentenceTransformer
import google.generativeai as genai

# --- Local Application Imports ---
from . import models, schemas
from .database import get_db

# ====================================================================
#                           INITIALIZATION
# ====================================================================

load_dotenv()
genai.configure(api_key=os.environ.get("GOOGLE_API_KEY"))

print("Initializing server: Loading AI models and ChromaDB client...")
try:
    embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
    llm_model = genai.GenerativeModel('gemini-1.5-flash-latest')
except Exception as e:
    print(f"❌ FATAL ERROR: Could not load AI models. Details: {e}")
    embedding_model = None
    llm_model = None

CHROMA_DB_PATH = os.path.join(os.path.dirname(__file__), "chroma_db_data")
try:
    chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    internship_collection = chroma_client.get_collection(name="internships")
    print("✅ ChromaDB 'internships' collection loaded successfully.")
except Exception as e:
    print(f"❌ FATAL ERROR: Could not load ChromaDB collection. Please run 'create_embeddings.py' first.")
    print(f"   Details: {e}")
    internship_collection = None

print("✅ AI Models and ChromaDB client loaded.")

app = FastAPI(title="AI Internship Recommendation Engine API")

# Define the origins that are allowed to make requests
# We include both the IPv4 and localhost versions
origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:8000"
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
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
    request_start_time = time.time()
    print("\n" + "="*50)
    print(f"RESUME GENERATION REQUEST RECEIVED for {data.name}")
    print("="*50)
    try:
        # Prompt for LLM
        prompt = (f"You are a top-tier professional resume writer. Your task is to enhance and format a user's raw resume data into a polished, professional resume in JSON format. The user will provide their name, email, phone, skills, and lists of experience and projects. You must return a JSON object with three keys: 'summary', 'experience_html', and 'projects_html'.\n\n"
                  f"1. **Summary:** Write a concise, powerful professional summary (3-4 sentences) that highlights the user's career goals, key strengths, and relevant skills based on their major, skills, and interests.\n"
                  f"2. **experience_html:** Convert the user's list of experience descriptions into a clean HTML unordered list (`<ul>` with `<li>` tags). Each list item should be a professionally written bullet point.\n"
                  f"3. **projects_html:** Convert the user's list of projects into a clean HTML unordered list (`<ul>` with `<li>` tags). Each list item should describe the project and the technologies used.\n\n"
                  f"**User Data:**\n"
                  f"Name: {data.name}\n"
                  f"Email: {data.email}\n"
                  f"Phone: {data.phone}\n"
                  f"Skills: {data.skills}\n"
                  f"Experience: {data.experience}\n"
                  f"Projects: {data.projects}\n\n"
                  f"**IMPORTANT:** Your response must be a single, valid JSON object and nothing else. Do not include any additional text, explanations, or code block markers (e.g., ```json).")

        print("1. Sending prompt to Gemini LLM...")
        response = llm_model.generate_content(prompt)
        print("2. Received response from LLM.")
        
        json_response = response.text.strip().replace("```json", "").replace("```", "").strip()
        enhanced_content = json.loads(json_response)
        print("3. Parsed LLM JSON response successfully.")
        
        rendered_html = templates.get_template("resume_template.html").render(
            name=data.name, email=data.email, phone=data.phone,
            summary=enhanced_content.get('summary', ''),
            experience_html=enhanced_content.get('experience_html', ''),
            projects_html=enhanced_content.get('projects_html', ''),
            skills=data.skills
        )
        print("4. Rendered HTML template with enhanced content.")
        
        pdf_bytes = HTML(string=rendered_html).write_pdf()
        print("5. Generated PDF successfully.")
        
        processing_time = time.time() - request_start_time
        print(f"✅ RESUME REQUEST COMPLETED in {processing_time:.2f} seconds.")
        print("="*50 + "\n")
        
        return Response(content=pdf_bytes, media_type="application/pdf", headers={"Content-Disposition": f"attachment; filename={data.name.replace(' ', '_')}_resume.pdf"})
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"An internal server error occurred during resume generation: {str(e)}")

# --- Internship Recommendation Endpoint ---
@app.post("/recommendations", response_model=List[schemas.Internship], tags=["Recommendations"])
async def get_recommendations(user_data: schemas.RecommendationRequest):
    request_start_time = time.time()
    print("\n" + "="*50)
    print("RECOMMENDATION REQUEST RECEIVED")
    print("="*50)

    if internship_collection is None:
        raise HTTPException(status_code=503, detail="Recommendation service is unavailable because the vector database is not loaded.")
    if embedding_model is None:
        raise HTTPException(status_code=503, detail="Recommendation service is unavailable because the embedding model is not loaded.")

    try:
        # STEP 1: LOG THE RAW INPUT
        print(f"1. RAW INPUT FROM FRONTEND:\n   {user_data.model_dump_json(indent=4)}")

        # STEP 2: LOG THE TEXT BEING SENT TO THE AI
        input_text = (
            f"Seeking an internship role in the field of {user_data.interests} "
            f"for a student majoring in {user_data.major}. "
            f"Key technical skills include {user_data.skills}."
        )
        print(f"\n2. CONSTRUCTED TEXT FOR AI EMBEDDING:\n   '{input_text}'")

        # STEP 3: LOG THE VECTOR CREATION
        user_vector = embedding_model.encode(input_text).tolist()
        print(f"\n3. AI VECTOR CREATED SUCCESSFULLY.\n   (Vector Dimension: {len(user_vector)})")

        # STEP 4: LOG THE DATABASE QUERY
        print("\n4. QUERYING VECTOR DATABASE to find top 5 matches...")
        results = internship_collection.query(query_embeddings=[user_vector], n_results=5)
        print("   ...QUERY COMPLETED.")

        # STEP 5: LOG THE RAW RESULTS FROM THE DATABASE
        print(f"\n5. RAW RESULTS FROM AI DATABASE:")
        if not results or not results.get('ids') or not results['ids'][0]:
            print("   !!! No results found in the database for this query. !!!")
            return []
        
        # Pretty print the raw results for clarity
        ids = results['ids'][0]
        distances = results['distances'][0]
        metadatas = results['metadatas'][0]
        for i in range(len(ids)):
            print(f"   - Match {i+1}: ID={ids[i]}, Distance={distances[i]:.4f}, Title='{metadatas[i].get('title', 'N/A')}'")
        
        # STEP 6: LOG THE FINAL PROCESSED OUTPUT
        final_recommendations = []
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
        
        print(f"\n6. FINAL PROCESSED DATA TO BE SENT TO FRONTEND:\n   {json.dumps(final_recommendations, indent=4)}")

        processing_time = time.time() - request_start_time
        print(f"\n✅ RECOMMENDATION REQUEST COMPLETED in {processing_time:.2f} seconds.")
        print("="*50 + "\n")
        
        return final_recommendations

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"An error occurred in the recommendation engine: {str(e)}")