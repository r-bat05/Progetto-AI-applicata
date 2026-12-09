"""MEMBRO 4 - STUB. Sostituire con VLM (Ollama) + pagine HTML."""
from pathlib import Path
from ..contracts import SceneGraph, VLMFeedback


def verify_render(render_path: Path, user_prompt: str, graph: SceneGraph) -> VLMFeedback:
    return VLMFeedback(is_valid=True)
