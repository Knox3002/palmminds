# app.py
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Depends
from fastapi.responses import JSONResponse
from typing import Optional, List, Dict, Any
import json, os, uuid, io
from utils import extract_text_from_bytes, chunk_fixed, chunk_semantic
from embeddings import embed_texts
from vector_store import get_vector_store
from db import get_db, DocumentMeta, Booking
from schemas import IngestResponse, ChatRequest, ChatResponse
from redis_client import append_message, get_messages
from sqlalchemy.orm import Session
from db import SessionLocal
from datetime import datetime
import hashlib

app = FastAPI(title="RAG Backend Assignment")

# instantiate vector store at startup if configured
VECTOR_STORE = None
try:
    VECTOR_STORE = get_vector_store()
except Exception as e:
    print("Vector store not configured:", e)

@app.post("/ingest", response_model=IngestResponse)
async def ingest_endpoint(file: UploadFile = File(...), chunk_strategy: str = Form("fixed"), metadata: Optional[str] = Form(None)):
    """
    Upload .txt or .pdf -> extract -> chunk -> embed -> upsert -> save metadata to DB
    metadata: JSON string (optional)
    """
    if VECTOR_STORE is None:
        raise HTTPException(status_code=400, detail="Vector DB not configured (set PINECONE_API_KEY or QDRANT_URL)")

    content = await file.read()
    filename = file.filename
    text = extract_text_from_bytes(filename, content)

    # select chunker
    if chunk_strategy == "fixed":
        chunks = chunk_fixed(text)
    elif chunk_strategy == "semantic":
        chunks = chunk_semantic(text)
    else:
        raise HTTPException(status_code=400, detail="Invalid chunk strategy")

    texts = [c["text"] for c in chunks]
    ids = [c["id"] for c in chunks]

    # embeddings
    vectors = embed_texts(texts)

    # metadata dict
    try:
        parsed_meta = json.loads(metadata) if metadata else {}
    except Exception:
        parsed_meta = {}

    # upsert to vector store
    # ensure metadata per chunk includes filename and parsed_meta
    metadatas = [{"filename": filename, "meta": parsed_meta} for _ in ids]
    VECTOR_STORE.upsert(ids, vectors, metadatas)

    # save metadata into SQL DB
    db = next(get_db())
    for cid in ids:
        dm = DocumentMeta(filename=filename, chunk_id=cid, metadata=json.dumps(parsed_meta))
        db.add(dm)
    db.commit()

    return IngestResponse(inserted_chunks=len(ids))

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(req: ChatRequest):
    """
    Custom RAG:
    - Embed question, query vector DB
    - Compose prompt with retrieved chunks + chat history (from Redis)
    - Call LLM via HF inference or OpenAI (fallback)
    - If LLM returns a JSON booking intent, save booking
    """
    if VECTOR_STORE is None:
        raise HTTPException(status_code=400, detail="Vector DB not configured")

    conv_id = req.conv_id
    question = req.question

    # store user message
    append_message(conv_id, "user", question)
    chat_history = get_messages(conv_id)

    # embed question
    q_vec = embed_texts([question])[0]

    # retrieve
    hits = VECTOR_STORE.query(q_vec, top_k=5)
    # make a compact context
    context_parts = []
    for h in hits:
        md = h.get("metadata", {})
        # Try to include the chunk text if stored in metadata (if not, backend could fetch chunk text from DB)
        context_parts.append(f"ChunkID:{h.get('id')} | meta:{md}")

    # build prompt for LLM
    history_text = "\n".join([f"{m['role']}: {m['text']}" for m in chat_history[-10:]])
    context_text = "\n".join(context_parts) if context_parts else "NO_CONTEXT"

    prompt = f"""
You are an assistant for an admin system. Use ONLY the provided context and chat history to answer the user's question.
Chat history:
{history_text}

Retrieved context:
{context_text}

User question:
{question}

If the user asks to book an interview, reply with a JSON object like:
{{ "intent":"book_interview", "name":"Name", "email":"a@b.com", "date":"YYYY-MM-DD", "time":"HH:MM" }}

Otherwise respond with a short helpful answer.
"""

    # call LLM: prefer HF inference then OpenAI
    answer_text = call_llm(prompt)

    # Try parse booking JSON
    booking_saved = False
    saved_booking = None
    try:
        import re
        m = re.search(r"\{.?\"intent\".?\}", answer_text, flags=re.S)
        if m:
            payload = json.loads(m.group(0))
            if payload.get("intent") == "book_interview":
                name = payload.get("name")
                email = payload.get("email")
                date = payload.get("date")
                time = payload.get("time")
                db = next(get_db())
                b = Booking(name=name, email=email, date=date, time=time)
                db.add(b)
                db.commit()
                booking_saved = True
                saved_booking = {"name": name, "email": email, "date": date, "time": time}
                append_message(conv_id, "system", f"Booked interview for {name} on {date} at {time}")
    except Exception:
        pass

    # append assistant reply
    append_message(conv_id, "assistant", answer_text)

    return ChatResponse(answer=answer_text if not booking_saved else f"Interview booked: {saved_booking}", sources=hits)

# Simple LLM call wrapper
def call_llm(prompt: str) -> str:
    # first try Hugging Face generation (inference API)
    hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
    model = os.getenv("HF_GEN_MODEL", "google/flan-t5-large")
    import requests, os
    if hf_token:
        url = f"https://api-inference.huggingface.co/models/{model}"
        headers = {"Authorization": f"Bearer {hf_token}"}
        try:
            resp = requests.post(url, headers=headers, json={"inputs": prompt}, timeout=60)
            data = resp.json()
            # HF often returns list with 'generated_text'
            if isinstance(data, list) and "generated_text" in data[0]:
                return data[0]["generated_text"]
            if isinstance(data, dict) and "generated_text" in data:
                return data["generated_text"]
            return str(data)
        except Exception as e:
            print("HF inference failed:", e)
    # fallback to OpenAI if configured
    if os.getenv("OPENAI_API_KEY"):
        import openai
        openai.api_key = os.getenv("OPENAI_API_KEY")
        r = openai.ChatCompletion.create(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), messages=[{"role":"user","content":prompt}], max_tokens=512, temperature=0)
        return r["choices"][0]["message"]["content"]
    raise RuntimeError("No LLM provider available (set HUGGINGFACEHUB_API_TOKEN or OPENAI_API_KEY)")