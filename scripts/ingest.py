import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma

def ingest_docs():
    pdf_path = "docs/Mohammed CV 2025.pdf"
    if not os.path.exists(pdf_path):
        print(f"Error: {pdf_path} not found in the docs folder.")
        return

    loader = PyPDFLoader(pdf_path)
    data = loader.load()
    
    # IMPROVED CHUNKING: Larger chunks to keep context together
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = text_splitter.split_documents(data)
    
    embeddings = OllamaEmbeddings(model="llama3.2")
    vector_db = Chroma.from_documents(
        documents=chunks, 
        embedding=embeddings,
        persist_directory="./data/chroma_db"
    )
    print(f"Success! Indexed {len(chunks)} chunks from your CV.")

if __name__ == "__main__":
    ingest_docs()
