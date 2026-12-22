"""MEMBRO 4 - API ufficiale del modulo (firma in src/interfaces.py)."""
from __future__ import annotations

from pathlib import Path

from ..contracts import SceneGraph, VLMFeedback
from .vlm.judge import evaluate_render


def verify_render(render_path: Path, user_prompt: str, graph: SceneGraph) -> VLMFeedback:
    """Il VLM confronta il render con il grafo e la richiesta.

    Non solleva eccezioni: se il VLM non e' raggiungibile restituisce is_valid=True
    con fix_suggestion che inizia per "VERIFICATION_SKIPPED".
    """
    return evaluate_render(Path(render_path), user_prompt, graph).feedback
