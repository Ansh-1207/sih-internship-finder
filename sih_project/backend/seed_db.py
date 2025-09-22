import os
import pandas as pd
from sqlalchemy import create_engine
from dotenv import load_dotenv
import time
import chromadb
from sentence_transformers import SentenceTransformer
import warnings

# Suppress specific pandas warnings related to future behavior
warnings.simplefilter(action='ignore', category=FutureWarning)

# --- CONFIGURATION ---
# Paths for CSV files, relative to where seed_db.py is executed.
# Assuming seed_db.py is in C:\Users\User\Desktop\SIH\sih_project\backend
# And CSVs are in C:\Users\User\Desktop\SIH\sih_project\backend\data
STUDENTS_CSV_PATH = './data/student 100.csv'
INTERNSHIPS_CSV_PATH = './data/internship 100.csv'

# ChromaDB path: This is set to put the ChromaDB data inside
# C:\Users\User\Desktop\SIH\sih_project\backend\chroma_db_data
# This matches the main.py logic's expectation assuming main.py is in backend/app
CHROMA_DB_PATH = os.path.join(os.path.dirname(__file__), "chroma_db_data")


def seed_database_and_chromadb():
    """
    Connects to the PostgreSQL database, populates it with data from CSV files,
    and then seeds the ChromaDB with internship embeddings.
    """
    print("--- Starting Database and ChromaDB Seeding ---")

    # Load environment variables
    load_dotenv()
    DATABASE_URL = os.environ.get("DATABASE_URL")

    if not DATABASE_URL:
        print("Error: DATABASE_URL not found. Make sure your .env file is correct.")
        return

    # --- Part 1: Seed PostgreSQL Database ---
    try:
        engine = create_engine(DATABASE_URL)
        print("PostgreSQL database engine created successfully.")

        # Populate Students Table
        print(f"Reading students data from {STUDENTS_CSV_PATH}...")
        students_df = pd.read_csv(STUDENTS_CSV_PATH)
        print(f"Found {len(students_df)} student records. Inserting into 'students' table...")
        # Use 'replace' to ensure a fresh table on each run, and let pandas infer types
        students_df.to_sql('students', con=engine, if_exists='replace', index=False)
        print("Students data inserted successfully into PostgreSQL.")
        time.sleep(1)

        # Populate Internships Table
        print(f"Reading internships data from {INTERNSHIPS_CSV_PATH}...")
        internships_df = pd.read_csv(INTERNSHIPS_CSV_PATH)
        print(f"Found {len(internships_df)} internship records. Inserting into 'internships' table...")
        # Use 'replace' and let pandas infer types for required_skills
        internships_df.to_sql('internships', con=engine, if_exists='replace', index=False)
        print("Internships data inserted successfully into PostgreSQL.")
        time.sleep(1)

    except FileNotFoundError as e:
        print(f"Error: Could not find a CSV data file. Make sure the path is correct. Details: {e}")
        return
    except Exception as e:
        print(f"An unexpected error occurred during PostgreSQL seeding: {e}")
        import traceback
        traceback.print_exc()
        return

    # --- Part 2: Seed ChromaDB ---
    print("\n--- Starting ChromaDB Seeding ---")

    try:
        # Ensure ChromaDB path exists
        os.makedirs(CHROMA_DB_PATH, exist_ok=True)
        chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
        print(f"ChromaDB client initialized at: {CHROMA_DB_PATH}")

        # Initialize the embedding model
        print("Loading SentenceTransformer model 'all-MiniLM-L6-v2'...")
        embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        print("SentenceTransformer model loaded.")

        # Create or get the collection
        print("Attempting to get or create 'internships' collection in ChromaDB...")
        # Using get_or_create_collection ensures it doesn't fail if already exists
        internship_collection = chroma_client.get_or_create_collection(name="internships")
        print("'internships' collection is ready.")

        # Clear existing embeddings for a fresh start.
        # This is safer than deleting the whole collection if other parts of ChromaDB are in use,
        # but for this specific app, deleting the whole collection would also work.
        if internship_collection.count() > 0:
            print(f"Clearing {internship_collection.count()} existing embeddings from ChromaDB 'internships' collection.")
            # Delete by ID if you know all IDs. A simpler way for a full clear:
            internship_collection.delete(where={}) # Delete all documents in the collection
            print("ChromaDB collection cleared.")
        
        # Prepare data for embedding
        documents = []
        metadatas = []
        ids = []

        # Iterate through the internships_df to create documents and metadata
        for index, row in internships_df.iterrows():
            # Combine relevant text fields for the document
            doc_text = (
                f"Title: {row['title']}. "
                f"Department: {row['department']}. "
                f"Location: {row['location']}. "
                f"Description: {row['description']}. "
                f"Required Skills: {row['required_skills']}"
            )
            documents.append(doc_text)

            # Store original data in metadata, crucial for retrieval or debugging
            metadatas.append({
                "title": row['title'],
                "department": row['department'],
                "location": row['location'],
                "description": row['description'],
                "required_skills": row['required_skills']
            })

            # Use a unique ID for each document, converting to string as ChromaDB expects string IDs
            ids.append(str(row['internship_id']))

        print(f"Generating embeddings for {len(documents)} internships and adding to ChromaDB...")
        embeddings = embedding_model.encode(documents).tolist()

        # Add to ChromaDB
        internship_collection.add(
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )
        print(f"Successfully added {len(embeddings)} embeddings to ChromaDB.")
        print(f"Total documents in ChromaDB collection: {internship_collection.count()}")

        print("\n--- Database and ChromaDB Seeding Complete ---")

    except Exception as e:
        print(f"An unexpected error occurred during ChromaDB seeding: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    seed_database_and_chromadb()