from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings

def inspect_db():
    embeddings = OllamaEmbeddings(model="llama3.2")
    vector_db = Chroma(persist_directory="./data/chroma_db", embedding_function=embeddings)
    
    print("Fetching all documents from the database...")
    # Get all documents (we know there are only 3)
    results = vector_db.get()
    
    print(f"\nTotal Documents Found: {len(results['documents'])}")
    print("="*50)
    
    for i, doc_text in enumerate(results['documents']):
        print(f"CHUNK {i+1}:")
        print("-" * 20)
        # Print the first 500 characters of each chunk to verify content
        print(doc_text[:500] + "...") 
        print("\n" + "="*50)

        # Check specifically for "95" or "IBM"
        if "95" in doc_text:
            print(f"--> FOUND '95' in Chunk {i+1}!")
        else:
            print(f"--> '95' NOT FOUND in Chunk {i+1}")
            
if __name__ == "__main__":
    inspect_db()
