# utils.py
from typing import List, Dict, Any
import hashlib
import re
from PyPDF2 import PdfReader
from io import BytesIO

def extract_text_from_bytes(filename: str, content: bytes) -> str:
    if filename.lower().endswith(".txt"):
        return content.decode("utf-8", errors="ignore")
    elif filename.lower().endswith(".pdf"):
        reader = PdfReader(BytesIO(content))
        pages = [p.extract_text() or "" for p in reader.pages]
        return "\n".join(pages)
    else:
        raise ValueError("Unsupported file type")

def chunk_fixed(text: str, size: int = 1000, overlap: int = 200) -> List[Dict[str, Any]]:
    chunks = []
    i = 0
    start = 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        chunk_text = text[start:end]
        cid = hashlib.sha1(f"fixed-{start}-{end}-{i}".encode()).hexdigest()
        chunks.append({"id": cid, "text": chunk_text, "start": start, "end": end})
        i += 1
        if end == n:
            break
        start = max(0, end - overlap)
    return chunks

def chunk_semantic(text: str, max_chars: int = 800) -> List[Dict[str, Any]]:
    sentences = re.split(r'(?<=[\.\?\!])\s+', text)
    chunks = []
    current = ""
    idx = 0
    for s in sentences:
        if len(current) + len(s) <= max_chars:
            current = current + (" " if current else "") + s
        else:
            cid = hashlib.sha1(f"semantic-{idx}".encode()).hexdigest()
            chunks.append({"id": cid, "text": current})
            idx += 1
            current = s
    if current:
        cid = hashlib.sha1(f"semantic-{idx}".encode()).hexdigest()
        chunks.append({"id": cid, "text": current})
    return chunks