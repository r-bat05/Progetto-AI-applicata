"""FIRME UFFICIALI dei 4 moduli - [BLOCCATO].
Ogni membro puo' scrivere quello che vuole nella propria cartella,
purche' esponga ESATTAMENTE queste funzioni (nel file api.py del modulo).
"""

# api.py espone funzioni semplici con questi nomi e parametri, senza self

from pathlib import Path # libreria standard di Python per la gestione dei percorsi dei file e delle directory in modo indipendente dal sistema operativo.
from typing import Callable, Optional, Protocol, Union # 
from .contracts import (AssetResult, SceneActionPlan, SceneGraph, VLMFeedback)

AssetResolver = Callable[[str], AssetResult] # Leggendo la riga pezzo per pezzo, significa «chiamo AssetResolver qualsiasi funzione che accetta una stringa e restituisce un AssetResult»

'''
Callable (importato da typing): indica un oggetto "chiamabile" con le parentesi tonde, quindi di fatto una funzione.

[str]: le parentesi quadre interne elencano i tipi degli argomenti in ingresso — qui ce n'è uno solo, una stringa (la descrizione dell'oggetto, es. "wooden desk").

AssetResult: il tipo del valore restituito dalla funzione, cioè il modello Pydantic che contiene il percorso del file .glb (mesh_path), la sorgente usata e lo score di similarità.
'''

class BlenderEngine(Protocol):          # Membro 1  -> src/blender_engine/api.py
    # definiamo una classe che rappresenta un protocollo per un motore di rendering basato su Blender. Un protocollo è una sorta di interfaccia che specifica quali metodi e attributi una classe deve implementare per essere considerata conforme al protocollo.
    # in questo caso, il protocollo BlenderEngine richiede che una classe implementi due metodi: apply_plan e render_scene.
    def apply_plan(self, graph: SceneGraph, plan: SceneActionPlan, resolver: AssetResolver) -> SceneGraph: ...
    def render_scene(self, graph: SceneGraph, output_dir: Path, tag: str = "step") -> tuple[SceneGraph, Path, Path]: """-> (grafo con bbox reali, output_dir/f'{tag}.png', output_dir/f'{tag}.glb')"""


class VoiceAgent(Protocol):             # Membro 2  -> src/voice_agent/api.py
    def plan_from_voice(self, command: Union[Path, str], graph: SceneGraph,
                        feedback: Optional[VLMFeedback] = None) -> SceneActionPlan:
        """command: path .wav oppure testo gia' trascritto"""


class AssetPipeline(Protocol):          # Membro 3  -> src/asset_pipeline/api.py
    def resolve_asset(self, description: str) -> AssetResult: ...


class Verifier(Protocol):               # Membro 4  -> src/eval_web/api.py
    def verify_render(self, render_path: Path, user_prompt: str,
                      graph: SceneGraph) -> VLMFeedback: ...