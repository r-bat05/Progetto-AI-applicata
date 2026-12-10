"""FIRME UFFICIALI dei 4 moduli - [BLOCCATO].
Ogni membro puo' scrivere quello che vuole nella propria cartella,
purche' esponga ESATTAMENTE queste funzioni (nel file api.py del modulo).
"""

# api.py espone funzioni semplici con questi nomi e parametri, senza self

from pathlib import Path
from typing import Callable, Optional, Protocol, Union
from .contracts import (AssetResult, SceneActionPlan, SceneGraph, VLMFeedback)

AssetResolver = Callable[[str], AssetResult]


class BlenderEngine(Protocol):          # Membro 1  -> src/blender_engine/api.py
    def apply_plan(self, graph: SceneGraph, plan: SceneActionPlan,
                   resolver: AssetResolver) -> SceneGraph: ...
    def render_scene(self, graph: SceneGraph, output_dir: Path,
                     tag: str = "step") -> tuple[SceneGraph, Path, Path]:
        """-> (grafo con bbox reali, output_dir/f'{tag}.png', output_dir/f'{tag}.glb')"""


class VoiceAgent(Protocol):             # Membro 2  -> src/voice_agent/api.py
    def plan_from_voice(self, command: Union[Path, str], graph: SceneGraph,
                        feedback: Optional[VLMFeedback] = None) -> SceneActionPlan:
        """command: path .wav oppure testo gia' trascritto"""


class AssetPipeline(Protocol):          # Membro 3  -> src/asset_pipeline/api.py
    def resolve_asset(self, description: str) -> AssetResult: ...


class Verifier(Protocol):               # Membro 4  -> src/eval_web/api.py
    def verify_render(self, render_path: Path, user_prompt: str,
                      graph: SceneGraph) -> VLMFeedback: ...