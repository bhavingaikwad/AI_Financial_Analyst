import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings # <--- NEW: Local Model
from langchain_chroma import Chroma

# Load PDF
PDF_PATH = "data/apple_10k_2025.pdf"
DB_PATH = "chroma_db"

def create_vector_db():
    print(f"📄 Loading PDF (First 3 pages)...")
    loader = PyPDFLoader(PDF_PATH)
    pages = loader.load()[:3] # Safety Mode

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = text_splitter.split_documents(pages)
    print(f"   -> Split into {len(chunks)} chunks.")

    # --- THE FIX: USE LOCAL AI (No Google API) ---
    print("💎 Downloading Local AI Model (all-MiniLM-L6-v2)...")
    # This runs on your laptop. No Rate Limits.
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    print("💾 Creating Database...")
    if os.path.exists(DB_PATH):
        import shutil
        shutil.rmtree(DB_PATH) # Clean start
        
    vector_db = Chroma.from_documents(
        documents=chunks, 
        embedding=embeddings, 
        persist_directory=DB_PATH
    )
    print("✅ Success! Database created with Local Embeddings.")

if __name__ == "__main__":
    create_vector_db()