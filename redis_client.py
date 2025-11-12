# redis_client.py
import os, json
import redis
from typing import List, Dict, Any

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
r = redis.from_url(REDIS_URL, decode_responses=True)

def append_message(conv_id: str, role: str, text: str) -> None:
    key = f"chat:{conv_id}"
    r.rpush(key, json.dumps({"role": role, "text": text}))

def get_messages(conv_id: str) -> List[Dict[str, Any]]:
    key = f"chat:{conv_id}"
    items = r.lrange(key, 0, -1)
    return [json.loads(x) for x in items]

def clear_messages(conv_id: str) -> None:
    r.delete(f"chat:{conv_id}")