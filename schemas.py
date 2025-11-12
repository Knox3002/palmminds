# schemas.py
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List

class IngestResponse(BaseModel):
    inserted_chunks: int

class ChatRequest(BaseModel):
    conv_id: str
    question: str

class ChatResponse(BaseModel):
    answer: str
    sources: Optional[List[Dict[str, Any]]]

class IngestForm(BaseModel):
    chunk_strategy: str = Field("fixed")
    metadata: Optional[Dict[str, Any]] = None