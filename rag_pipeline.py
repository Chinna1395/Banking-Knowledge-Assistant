# ============================================
# RAG Pipeline — Citi Bank FAQ
# Built with LangChain + ChromaDB + Ollama
# Production-ready version
# ============================================

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
import requests


# Step 1 — Load document

print("Step 1: Loading document...")

with open("citi_faq.txt", "r") as f:
    raw_text = f.read()

print(f"Document loaded. Total characters: {len(raw_text)}")


# Step 2 — Chunk the document

print("\nStep 2: Chunking document...")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,       # Production: 500-1000
    chunk_overlap=100     # 20% overlap rule
)

chunks = text_splitter.create_documents([raw_text])
print(f"Total chunks created: {len(chunks)}")

# Step 3 — Embed and store in ChromaDB

print("\nStep 3: Creating embeddings...")

embedding_model = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory="./chroma_db"
)

print("Embeddings stored in ChromaDB!")


# Step 4 — Retrieve with similarity search


print("\nStep 4: Retrieving relevant chunks...")

user_question = "How long is OTP valid?"

retrieved_chunks = vectorstore.similarity_search(
    user_question,
    k=2
)

# Remove duplicates manually
seen = set()
unique_chunks = []
for chunk in retrieved_chunks:
    if chunk.page_content not in seen:
        seen.add(chunk.page_content)
        unique_chunks.append(chunk)

print(f"User Question: {user_question}")
for i, chunk in enumerate(unique_chunks):
    print(f"Chunk {i+1}: {chunk.page_content}")


# Step 5 — Build prompt and call LLM

print("\nStep 5: Sending to LLM...")

context = "\n\n".join([
    f"Source {i+1}: {chunk.page_content}"
    for i, chunk in enumerate(unique_chunks)
])

prompt = f"""You are a Citi Bank customer assistant.
Answer the user's question ONLY using the context below.
If the answer is not found, say:
'I don't have that information. Please contact our support team.'

CONTEXT:
{context}

USER QUESTION:
{user_question}

ANSWER:"""

# Call Ollama LLM with error handling
try:
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "llama3.2",
            "prompt": prompt,
            "stream": False
        },
        timeout=30
    )
    response.raise_for_status()
    final_answer = response.json()["response"]

except requests.exceptions.Timeout:
    final_answer = "Request timed out. Please try again."
except requests.exceptions.ConnectionError:
    final_answer = "LLM service unavailable. Please contact support."
except Exception as e:
    final_answer = f"Error: {str(e)}"

print(f"\nFinal Answer:\n{final_answer}")
print("\nRAG Pipeline Complete!")