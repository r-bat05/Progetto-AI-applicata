"""MEMBRO 2 - STUB. Sostituire con faster-whisper + Ollama structured outputs."""
from pathlib import Path
from typing import Optional, Union
from ..contracts import Action, SceneActionPlan, SceneGraph, VLMFeedback


def plan_from_voice(command: Union[Path, str], graph: SceneGraph,
                    feedback: Optional[VLMFeedback] = None) -> SceneActionPlan:
    text = str(command)
    return SceneActionPlan(transcript=text, actions=[
        Action(op="move_relative", object_id="lamp_01",
               relation="left_of", target_id="desk_01")])
