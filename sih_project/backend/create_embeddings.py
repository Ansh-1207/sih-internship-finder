import os
import chromadb
from sentence_transformers import SentenceTransformer
from sqlalchemy.orm import Session
from app.database import SessionLocal
from app.models import Internship

# --- Configuration ---
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
CHROMA_DB_PATH = os.path.join(os.path.dirname(__file__), "chroma_db_data")
COLLECTION_NAME = "internships"

def create_and_seed_embeddings():
    """
    Reads data from the main SQL database, creates rich embeddings,
    and seeds them into a new ChromaDB vector database.
    """
    print("--- Starting Embedding Generation and Seeding Process ---")
    
    chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)

    # 1. Delete the old collection if it exists for a fresh start
    try:
        if COLLECTION_NAME in [c.name for c in chroma_client.list_collections()]:
            print(f"Deleting existing collection: '{COLLECTION_NAME}'")
            chroma_client.delete_collection(name=COLLECTION_NAME)
    except Exception as e:
        print(f"Error deleting collection: {e}")
        return

    # 2. Create a new collection with the 'cosine' distance metric
    print(f"Creating new collection: '{COLLECTION_NAME}'")
    internship_collection = chroma_client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    # 3. Fetch data from the main database
    db: Session = SessionLocal()
    try:
        internships = db.query(Internship).all()
        if not internships:
            print("❌ ERROR: No internships found in the main database. Please seed it first.")
            return
        
        print(f"Found {len(internships)} internships to process.")

        documents, metadatas, ids = [], [], []

        for intern in internships:
            # Create a descriptive sentence for better semantic search
            context_rich_text = (
                f"Job Title: {intern.title}. "
                f"Field of work: {intern.department}. "
                f"Job Description: {intern.description} "
                f"Required technical skills include: {intern.required_skills}."
            )
            documents.append(context_rich_text)
            metadatas.append({
                "title": intern.title,
                "company": "Placeholder Company",
                "description": intern.description,
                "location": intern.location,
                "required_skills": intern.required_skills
            })
            ids.append(str(intern.internship_id))

        print("Generating embeddings for all documents...")
        embeddings = embedding_model.encode(documents).tolist()
        
        internship_collection.add(
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )
        
        print(f"✅ Successfully added {len(internships)} embeddings to ChromaDB.")

    finally:
        db.close()

# This makes the script runnable from the command line
if __name__ == "__main__":
    create_and_seed_embeddings()

