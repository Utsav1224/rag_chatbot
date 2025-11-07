# ingest_docs.py
import os
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# Path for vector database
CHROMA_DB_DIR = "chroma_db"
DATA_DIR = "data"

def load_documents():
    """Load all documents from the data folder (PDFs and text files)."""
    print("Loading documents...")
    all_docs = []
    
    # Load PDF files
    try:
        pdf_loader = DirectoryLoader(DATA_DIR, glob="**/*.pdf", loader_cls=PyPDFLoader)
        pdf_docs = pdf_loader.load()
        all_docs.extend(pdf_docs)
        print(f"Loaded {len(pdf_docs)} PDF document(s).")
    except Exception as e:
        print(f"No PDF files found or error loading PDFs: {e}")
    
    # Load text files
    try:
        text_loader = DirectoryLoader(DATA_DIR, glob="**/*.txt", loader_cls=TextLoader)
        text_docs = text_loader.load()
        all_docs.extend(text_docs)
        print(f"Loaded {len(text_docs)} text document(s).")
    except Exception as e:
        print(f"No text files found or error loading text files: {e}")
    
    print(f"Total loaded: {len(all_docs)} documents.")
    return all_docs

def split_documents(docs):
    """Split documents into smaller text chunks."""
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(docs)
    print(f"Split into {len(chunks)} chunks.")
    return chunks

def create_vector_store(chunks):
    """Create ChromaDB vector store using HuggingFace embeddings."""
    print("Creating local embeddings (no API key needed)...")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    # ChromaDB automatically persists when persist_directory is specified
    # No need to call db.persist() in newer versions
    db = Chroma.from_documents(chunks, embeddings, persist_directory=CHROMA_DB_DIR)
    print("Vector store created and persisted successfully!")

if __name__ == "__main__":
    docs = load_documents()
    chunks = split_documents(docs)
    create_vector_store(chunks)
