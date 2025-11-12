# RAG Backend Assignment

FastAPI backend with:
- Document Ingestion API (upload .txt/.pdf, fixed or semantic chunking, embeddings → upsert to Pinecone/Qdrant, store metadata in SQL)
- Conversational RAG API (custom retrieval, Redis chat memory, multi-turn)
- Interview booking via LLM (stores booking info in DB)

## Quick start (Windows PowerShell)

1. Create venv and install:
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt