"""MEMBRO 2 - API ufficiale del modulo (firma in src/interfaces.py)."""
from pathlib import Path
from typing import Optional, Union

from src.contracts import SceneActionPlan, SceneGraph, VLMFeedback
from src.voice_agent.planner import Session, plan_command

AUDIO_EXT = (".wav", ".mp3", ".m4a", ".flac", ".ogg")
_sessions: dict[str, Session] = {}   # una memoria multi-turno per scena


def reset_session(scene_id: Optional[str] = None) -> None:
    if scene_id is None:
        _sessions.clear()
    else:
        _sessions.pop(scene_id, None)


def _is_audio(command: Union[Path, str]) -> bool:
    return str(command).lower().endswith(AUDIO_EXT) and Path(command).exists()


def plan_from_voice(command: Union[Path, str], graph: SceneGraph,
                    feedback: Optional[VLMFeedback] = None) -> SceneActionPlan:
    """command: path audio (.wav...) oppure testo già trascritto.
    Se `feedback` non è valido (ciclo VLM) il turno viene ripianificato e sostituisce
    l'ultimo nella cronologia."""
    if _is_audio(command):
        from src.voice_agent.stt import transcribe
        text = transcribe(Path(command))
    else:
        text = str(command).strip()
    session = _sessions.setdefault(graph.scene_id, Session())
    plan = plan_command(graph, text, feedback, session)
    plan.transcript = text
    session.add(text, plan, replace=feedback is not None)
    return plan
