import os
import sys
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

def start_chat():
    if not os.path.exists("./data/chroma_db"):
        print("Error: Vector database not found. Run ingest.py first.")
        return

    # 1. Setup Models
    embeddings = OllamaEmbeddings(model="llama3.2")
    llm = ChatOllama(model="llama3.2", temperature=0) # Defined before use
    
    # 2. Setup Vector DB
    vector_db = Chroma(persist_directory="./data/chroma_db", embedding_function=embeddings)
    
    # With 3 large chunks, retrieving k=3 effectively means looking at the WHOLE CV
    retriever = vector_db.as_retriever(search_kwargs={"k": 3})

    # 3. Define the Prompt
    template = """
    You are Mohammed's Professional AI Assistant. 
    Answer the question using ONLY the CV context provided below.
    Permission granted to share: Email (hasheabduljabbar@gmail.com) and Mobile (0791885979).
    
    Context: {context}
    
    Question: {question}
    
    Answer:"""
    
    prompt = ChatPromptTemplate.from_template(template)

    # 4. Chain Logic
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    print("\n" + "="*50 + "\nCV ASSISTANT (V2.3 - FULL CONTEXT) ONLINE\n" + "="*50)
    
    while True:
        user_input = input("\nRecruiter: ")
        if user_input.lower() == 'exit':
            break
        
        print("Searching CV...")
        try:
            response = chain.invoke(user_input)
            print(f"\nAI: {response}")
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    start_chat()
