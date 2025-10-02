🧠 Project Overview

This project implements a Retrieval-Augmented Generation (RAG) pipeline for medical question answering.

Retrieves relevant passages from PDFs

Uses LLMs to generate contextually accurate responses

Avoids hallucinations by grounding answers in retrieved documents

Interfaces:

connect_memory_with_llm.py – CLI prototype using HuggingFace LLM

medibot.py – Streamlit chat UI using Groq-hosted LLM

✨ Features

⚡ Fast semantic search with FAISS vector store

🧩 Modular prompt templates for flexible query handling

🧠 Supports HuggingFace and Groq LLMs

📄 Shows source documents used for answers

💾 Cached vector store for performance

🏗 Architecture
<details> <summary>Click to expand architecture diagram</summary>
PDF(s) --> Text Splitter --> Embeddings --> FAISS Index
   │
User Query --> Retriever (top-k)
   │
Prompt Assembly --> LLM Generation --> Answer + Sources

</details>
📂 Project Structure
File	Purpose
create_memory_for_llm.py	Build FAISS index from PDFs
connect_memory_with_llm.py	CLI interface for RAG queries
medibot.py	Streamlit chat UI with FAISS retrieval
vectorstore/db_faiss	Persisted FAISS index
data/	Source PDF documents
🔐 Environment Variables

Create a .env file:

HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxx
GROQ_API_KEY=groq_xxxxxxxxxxxxx


Optional:

EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
HUGGINGFACE_REPO_ID=mistralai/Mistral-7B-Instruct-v0.3

⚙️ Installation
<details> <summary>Click to expand installation steps</summary>
# 1. Create virtual environment
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 3. Set environment variables
export HF_TOKEN=hf_...
export GROQ_API_KEY=groq_...

</details>
🗂 Building the Vector Store
<details> <summary>Click to expand instructions</summary>
python create_memory_for_llm.py


Loads PDFs from data/

Splits text into chunks

Embeds chunks with SentenceTransformer

Saves FAISS index in vectorstore/db_faiss

Example snippet:

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

loader = PyPDFLoader("data/The_GALE_ENCYCLOPEDIA_of_MEDICINE_SECOND.pdf")
docs = loader.load()
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
chunks = splitter.split_documents(docs)
emb = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = FAISS.from_documents(chunks, emb)
db.save_local("vectorstore/db_faiss")

</details>
💬 Usage
<details> <summary>Click to expand usage instructions</summary>

CLI:

python connect_memory_with_llm.py


Ask queries like:

> How is hypertension managed?


Streamlit UI:

streamlit run medibot.py


Open the URL shown in browser and start chatting.

</details>
🛠 Customization

Prompt templates: Edit CUSTOM_PROMPT_TEMPLATE in scripts

Switch embedding mode: Local vs HuggingFace API

vectorstore = get_vectorstore_hf_api(os.environ["HF_TOKEN"])

🧪 Quick Test
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

emb = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
db = FAISS.load_local('vectorstore/db_faiss', emb)
db.similarity_search('What is diabetes?', k=2)

🐛 Troubleshooting
<details> <summary>Click to expand common issues</summary>
Issue	Cause	Fix
FAISS.load_local ... file not found	Vector store missing	Run create_memory_for_llm.py
Empty / irrelevant answers	Low k or chunk size mismatch	Adjust search_kwargs or rebuild index
Hallucinations	LLM ignoring context	Tighten prompt, reduce temperature
Missing token	HF_TOKEN / GROQ_API_KEY not set	Export or add to .env
</details>
