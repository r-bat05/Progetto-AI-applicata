"""Client LLM/VLM unico, OpenAI-compatibile - [BLOCCATO].
Per cambiare provider (Ollama / Google AI Studio / Groq / OpenRouter) basta .env.
"""
import base64
import os
from pathlib import Path
from typing import Optional, Type, TypeVar
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

load_dotenv()
client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
    api_key=os.getenv("LLM_API_KEY", "ollama"),
)
MODEL = os.getenv("LLM_MODEL", "qwen3-vl:8b")
VLM_MODEL = os.getenv("VLM_MODEL", MODEL)
T = TypeVar("T", bound=BaseModel)


def image_to_data_url(image_path: Path) -> str:
    """Converte un'immagine locale (es. render.png) in data URL base64 per il VLM."""
    b64 = base64.b64encode(image_path.read_bytes()).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def structured_chat(
    messages: list[dict],
    schema: Type[T],
    temperature: float = 0.0,
    model: Optional[str] = None,
) -> T:
    """Chiama il modello forzando un JSON conforme a `schema` (Pydantic)."""
    r = client.chat.completions.create(
        model=model or MODEL,
        temperature=temperature,
        messages=messages,
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": schema.__name__,
                "schema": schema.model_json_schema(),
            },
        },
    )
    return schema.model_validate_json(r.choices[0].message.content)