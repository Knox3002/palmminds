# embeddings.py
from typing import List
import os

EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "hf")  # "hf" or "openai"

def embed_texts_local(texts: List[str]) -> List[List[float]]:
    # uses sentence-transformers local model
    from sentence_transformers import SentenceTransformer
    model_name = os.getenv("HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    model = SentenceTransformer(model_name)
    vectors = model.encode(texts, convert_to_numpy=True).tolist()
    return vectors

def embed_texts_hf_inference(texts: List[str]) -> List[List[float]]:
    # uses HF inference embedding endpoint if model supports embeddings; requires HUGGINGFACEHUB_API_TOKEN
    import requests, os, json
    hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
    model = os.getenv("HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    headers = {"Authorization": f"Bearer {hf_token}", "Content-Type": "application/json"}
    api_url = f"https://api-inference.huggingface.co/pipeline/feature-extraction/{model}"
    resp = requests.post(api_url, headers=headers, json={"inputs": texts})
    resp.raise_for_status()
    return resp.json()  # list of embeddings

def embed_texts_openai(texts: List[str]) -> List[List[float]]:
    import openai, os
    openai.api_key = os.getenv("OPENAI_API_KEY")
    res = openai.Embedding.create(model="text-embedding-3-small", input=texts)
    return [d["embedding"] for d in res["data"]]

def embed_texts(texts: List[str]) -> List[List[float]]:
    if EMBEDDING_PROVIDER == "openai":
        return embed_texts_openai(texts)
    # prefer HF inference if token present, else local
    if os.getenv("HUGGINGFACEHUB_API_TOKEN"):
        try:
            return embed_texts_hf_inference(texts)
        except Exception:
            pass
    return embed_texts_local(texts)