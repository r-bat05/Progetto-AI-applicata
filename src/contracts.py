"""CONTRATTI CONDIVISI - [BLOCCATO]: modificare solo previo accordo di gruppo.
Ammesse solo aggiunte di campi opzionali: mai rinominare o rimuovere.

Unico vocabolario dei dati scambiati tra i 4 moduli.

CONVENZIONI
- Unita' in metri, Z verso l'alto (scena Blender), rotazioni in GRADI.
- Assi: destra = +X, sinistra = -X, davanti = -Y, dietro = +Y
  (riferiti al mondo, NON alla posizione corrente della camera).
- Origine oggetti (pivot): centro della base inferiore (bottom-center della bbox).
- Percorsi: relativi alla radice del repository, con "/".
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

Vec3 = tuple[float, float, float]

Relation = Literal["on_top_of", "next_to", "left_of", "right_of", "in_front_of", "behind"]
FlythroughPreset = Literal["orbit", "dolly_in", "pan_left", "pan_right"]
LightingPreset = Literal["morning_sun", "midday", "evening_warm", "night", "studio"]
MaterialPreset = Literal["oak_wood", "walnut_wood", "brushed_brass",
                         "black_metal", "white_plastic", "gray_fabric", "glass"]


class Contract(BaseModel):
    """Base comune: i campi sconosciuti generano errore."""
    model_config = ConfigDict(extra="forbid")


class SpatialRelation(Contract):
    relation: Relation
    target_id: str                            # es. "desk_01"
    offset_m: float = 0.05                    # margine; ignorato per on_top_of


class SceneObject(Contract):
    id: str                                   # es. "lamp_01"
    description: str                          # in INGLESE, usata da CLIP/TripoSR
    mesh_path: Optional[str] = None           # .glb trovato o generato
    position: Vec3 = (0.0, 0.0, 0.0)
    rotation_deg: Vec3 = (0.0, 0.0, 0.0)
    scale: float = Field(1.0, gt=0)
    material_preset: Optional[MaterialPreset] = None  # None = materiale originale
    bbox_size: Optional[Vec3] = None          # dimensioni reali (scritte dal Modulo A)
    spatial_relations: list[SpatialRelation] = Field(default_factory=list)


class CameraKeyframe(Contract):
    frame: int
    position: Vec3
    target: Vec3
    focal_mm: float = Field(35.0, gt=0)


class SceneGraph(Contract):
    scene_id: str
    lighting_preset: LightingPreset = "morning_sun"
    camera_position: Vec3 = (0.0, -4.0, 2.0)
    camera_target: Vec3 = (0.0, 0.0, 0.8)
    camera_focal_mm: float = Field(35.0, gt=0)
    flythrough_keyframes: list[CameraKeyframe] = Field(default_factory=list)
    objects: list[SceneObject] = Field(default_factory=list)

    @model_validator(mode="after")
    def _unique_ids(self):
        ids = [o.id for o in self.objects]
        if len(ids) != len(set(ids)):
            raise ValueError("id degli oggetti duplicati")
        return self


class Action(Contract):
    """Campi usati da ciascuna op (* = obbligatorio):

    add_object       object_id*, description*, relations, material_preset
    remove_object    object_id*
    move_relative    object_id*, relations*  (sostituiscono quelle esistenti)
    transform_object object_id*, position_delta, rotation_delta_deg, scale_factor
    set_material     object_id*, material_preset*
    set_light        lighting_preset*
    set_camera       camera_focal_mm, camera_height_delta,
                     camera_distance_factor, camera_orbit_deg
    animate_camera   flythrough_preset*

    object_id in add_object e' scelto dal Modulo B (es. "lamp_01"), cosi'
    le azioni successive dello stesso piano possono riferirsi all'oggetto.
    position_delta mantiene la relazione on_top_of e rimuove le altre.
    """
    op: Literal[
        "add_object",
        "remove_object",
        "move_relative",
        "transform_object",
        "set_material",
        "set_light",
        "set_camera",
        "animate_camera",
    ]
    object_id: Optional[str] = None
    description: Optional[str] = None         # in INGLESE
    relations: list[SpatialRelation] = Field(default_factory=list)
    position_delta: Optional[Vec3] = None     # metri, assi del mondo
    rotation_delta_deg: Optional[Vec3] = None
    scale_factor: Optional[float] = Field(None, gt=0)
    material_preset: Optional[MaterialPreset] = None
    lighting_preset: Optional[LightingPreset] = None
    camera_focal_mm: Optional[float] = Field(None, gt=0)
    camera_height_delta: Optional[float] = None       # metri, positivo = piu' alta
    camera_distance_factor: Optional[float] = Field(None, gt=0)  # <1 = piu' vicina
    camera_orbit_deg: Optional[float] = None  # attorno al target, positivo = antiorario dall'alto
    flythrough_preset: Optional[FlythroughPreset] = None

    @model_validator(mode="after")
    def _required_fields(self):
        required = {
            "add_object": ("object_id", "description"),
            "remove_object": ("object_id",),
            "move_relative": ("object_id", "relations"),
            "transform_object": ("object_id",),
            "set_material": ("object_id", "material_preset"),
            "set_light": ("lighting_preset",),
            "set_camera": (),
            "animate_camera": ("flythrough_preset",),
        }
        missing = [f for f in required[self.op] if not getattr(self, f)]
        if missing:
            raise ValueError(f"{self.op}: campi mancanti {missing}")
        return self


class SceneActionPlan(Contract):
    transcript: str = ""
    actions: list[Action]


class AssetResult(Contract):
    """Risultato del Modulo C.

    mesh_path: .glb in metri, dimensioni plausibili, origine al centro della
      base. Nel file e' Y-up (standard glTF) con il fronte verso +Z; Blender
      lo converte in Z-up con il fronte verso -Y.
    similarity_score: miglior punteggio nel catalogo, anche se si usa TripoSR.
    Se tutto fallisce: cubo di prova, source="mock", score 0.0, senza eccezioni.
    """
    mesh_path: str
    source: Literal["polyhaven_clip", "triposr", "mock"]
    similarity_score: float
    metadata: dict = Field(default_factory=dict)


class VLMFeedback(Contract):
    is_valid: bool
    missing_objects: list[str] = Field(default_factory=list)
    failed_relations: list[str] = Field(default_factory=list)
    fix_suggestion: str = ""


class RunLog(Contract):
    """Una iterazione della pipeline: usata dalle pagine HTML (Modulo D)."""
    run_id: str
    turn: int
    user_command: str
    verification_enabled: bool = True         # benchmark con/senza ciclo VLM
    audio_path: Optional[str] = None
    plan: Optional[SceneActionPlan] = None
    graph_before: Optional[SceneGraph] = None
    graph_after: Optional[SceneGraph] = None
    render_path: Optional[str] = None
    glb_path: Optional[str] = None
    assets: list[AssetResult] = Field(default_factory=list)
    vlm_feedback: Optional[VLMFeedback] = None
    attempt: int = 0
    duration_s: float = 0.0