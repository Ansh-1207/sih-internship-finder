import os
import csv
import chromadb
from sentence_transformers import SentenceTransformer

# --- Configuration ---
# The correct relative path to your data directory.
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
DATA_FILE = os.path.join(DATA_DIR, "C:/Users/User/Desktop/SIH/sih_project/backend/data/internship 100.csv")

CHROMA_DB_PATH = os.path.join(os.path.dirname(__file__), "chroma_db_data")
COLLECTION_NAME = "internships"

# --- Initialization ---
print("Initializing ChromaDB and SentenceTransformer...")
try:
    chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
except Exception as e:
    print(f"❌ FATAL ERROR: Could not initialize models or ChromaDB client. Details: {e}")
    exit()

# Create or get the collection
print(f"Checking for existing collection '{COLLECTION_NAME}'...")
try:
    internship_collection = chroma_client.get_collection(name=COLLECTION_NAME)
    print("Collection found. Deleting old data...")
    chroma_client.delete_collection(name=COLLECTION_NAME)
    internship_collection = chroma_client.create_collection(name=COLLECTION_NAME)
    print("Collection reset.")
except Exception as e:
    print("Collection not found. Creating new collection...")
    internship_collection = chroma_client.create_collection(name=COLLECTION_NAME)
    print("New collection created.")

# --- Data Loading and Processing ---
print(f"Loading data from {DATA_FILE} and generating embeddings...")
documents = []
metadatas = []
ids = []
processed_count = 0

try:
    with open(DATA_FILE, mode='r', encoding='utf-8') as file:
        reader = csv.DictReader(file)
        for row in reader:
            # Combine relevant fields into a single text string for the embedding model.
            embedding_text = (
                f"Title: {row.get('title', '')}. "
                f"Department: {row.get('department', '')}. "
                f"Skills: {row.get('required_skills', '')}. "
                f"Description: {row.get('description', '')}"
            )
            
            documents.append(embedding_text)
            
            # Use a temporary dictionary to build metadata and filter out None values.
            temp_metadata = {
                "title": row.get("title", None),
                "department": row.get("department", None),
                "location": row.get("location", None),
                "description": row.get("description", None),
                "required_skills": row.get("required_skills", None)
            }
            
            # FILTER: Create a new dictionary with only non-null values
            # This is the key fix to prevent the TypeError.
            filtered_metadata = {k: v for k, v in temp_metadata.items() if v is not None}
            metadatas.append(filtered_metadata)

            id_value = row.get("internship_id", processed_count)
            ids.append(str(id_value))
            
            processed_count += 1
            if processed_count % 10 == 0:
                print(f"Processed {processed_count} rows...")

except FileNotFoundError:
    print(f"❌ ERROR: The file '{DATA_FILE}' was not found. Please check the file path.")
    exit()
except Exception as e:
    print(f"❌ An error occurred during data processing: {e}")
    exit()

# --- Embedding Generation and Adding to DB ---
if not documents:
    print("⚠️ No data was processed. The database will be empty. Please check your CSV file.")
else:
    print(f"Generating embeddings for {len(documents)} documents. This may take a while...")
    embeddings = embedding_model.encode(documents).tolist()
    print("✅ Embeddings generated.")

    print("Adding embeddings to ChromaDB collection...")
    internship_collection.add(
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
        ids=ids
    )
    print(f"✅ Successfully added {len(embeddings)} items to the '{COLLECTION_NAME}' collection.")