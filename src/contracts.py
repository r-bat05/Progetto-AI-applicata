"""CONTRATTI CONDIVISI - [BLOCCATO]: modificare solo previo accordo di gruppo.

Unico vocabolario dei dati scambiati tra i 4 moduli.
Convenzioni: unita' Blender (metri), Z verso l'alto, rotazioni in GRADI.
Origine oggetti (pivot): centro della base inferiore (bottom-center della bbox).
"""
from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field

Vec3 = tuple[float, float, float]

Relation = Literal["on_top_of", "next_to", "left_of", "right_of", "in_front_of", "behind"]
FlythroughPreset = Literal["orbit", "dolly_in", "pan_left", "pan_right"]


class SpatialRelation(BaseModel):
    relation: Relation
    target_id: str  # es. "desk_01"
    offset_m: float = 0.05


class SceneObject(BaseModel):
    id: str                                   # es. "lamp_01"
    description: str                          # usato da CLIP/TripoSR
    mesh_path: Optional[str] = None           # .glb trovato o generato
    position: Vec3 = (0.0, 0.0, 0.0)
    rotation_deg: Vec3 = (0.0, 0.0, 0.0)
    scale: float = 1.0
    material_preset: Optional[str] = None     # es. "oak_wood", "brushed_brass"
    bbox_size: Optional[Vec3] = None          # dimensioni reali (scritte dal Modulo A)
    spatial_relation: Optional[SpatialRelation] = None


class CameraKeyframe(BaseModel):
    frame: int
    position: Vec3
    target: Vec3
    focal_mm: float = 35.0


class SceneGraph(BaseModel):
    scene_id: str
    lighting_preset: str = "morning_sun"
    camera_position: Vec3 = (3.0, -3.0, 2.0)
    camera_target: Vec3 = (0.0, 0.0, 0.8)
    camera_focal_mm: float = 35.0
    flythrough_keyframes: list[CameraKeyframe] = Field(default_factory=list)
    objects: list[SceneObject] = Field(default_factory=list)


class Action(BaseModel):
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
    description: Optional[str] = None         # per add_object
    relation: Optional[Relation] = None       # per add_object / move_relative
    target_id: Optional[str] = None
    offset_m: Optional[float] = None          # margine o spostamento fine
    rotation_delta_deg: Optional[Vec3] = None # per transform_object (es. correzione VLM)
    scale_factor: Optional[float] = None      # per transform_object
    material_preset: Optional[str] = None     # per add_object / set_material
    lighting_preset: Optional[str] = None     # per set_light
    camera_focal_mm: Optional[float] = None   # per set_camera
    camera_height_delta: Optional[float] = None
    flythrough_preset: Optional[FlythroughPreset] = None  # per animate_camera


class SceneActionPlan(BaseModel):
    transcript: str = ""
    actions: list[Action]


class AssetResult(BaseModel):
    mesh_path: str
    source: Literal["polyhaven_clip", "triposr", "mock"]
    similarity_score: float
    metadata: dict = Field(default_factory=dict)


class VLMFeedback(BaseModel):
    is_valid: bool
    missing_objects: list[str] = Field(default_factory=list)
    failed_relations: list[str] = Field(default_factory=list)
    fix_suggestion: str = ""


class RunLog(BaseModel):
    """Una iterazione della pipeline: usata dalle pagine HTML (Modulo D)."""
    run_id: str
    turn: int
    user_command: str
    plan: Optional[SceneActionPlan] = None
    graph_before: Optional[SceneGraph] = None
    graph_after: Optional[SceneGraph] = None
    render_path: Optional[str] = None
    glb_path: Optional[str] = None
    assets: list[AssetResult] = Field(default_factory=list)
    vlm_feedback: Optional[VLMFeedback] = None
    attempt: int = 0
    duration_s: float = 0.0