from pathlib import Path
from ..contracts import (
    SceneActionPlan,
    SceneGraph,
    SceneObject,
    SpatialRelation,
)
from ..interfaces import AssetResolver
from .engine import render_scene as _render_scene


def apply_plan(
    graph: SceneGraph, plan: SceneActionPlan, resolver: AssetResolver
) -> SceneGraph:
    """Applica al SceneGraph le azioni decise dall'LLM (Modulo B),
    chiamando il resolver (Modulo C) quando vanno aggiunti nuovi oggetti.
    """
    g = graph.model_copy(deep=True)

    for a in plan.actions:
        if a.op == "add_object" and a.object_id:
            desc = a.description or a.object_id
            asset = resolver(desc)
            rel = (
                SpatialRelation(relation=a.relation, target_id=a.target_id)
                if a.relation and a.target_id
                else None
            )
            # Evita duplicati se l'id esiste gia': lo sostituisce
            g.objects = [o for o in g.objects if o.id != a.object_id]
            g.objects.append(
                SceneObject(
                    id=a.object_id,
                    description=desc,
                    mesh_path=asset.mesh_path,
                    spatial_relation=rel,
                )
            )

        elif a.op == "remove_object" and a.object_id:
            g.objects = [o for o in g.objects if o.id != a.object_id]

        elif a.op == "move_relative" and a.object_id and a.relation and a.target_id:
            for obj in g.objects:
                if obj.id == a.object_id:
                    obj.spatial_relation = SpatialRelation(
                        relation=a.relation,
                        target_id=a.target_id,
                    )
                    break

        elif a.op == "set_light" and a.lighting_preset:
            g.lighting_preset = a.lighting_preset

        elif a.op == "set_camera":
            if a.camera_focal_mm is not None:
                g.camera_focal_mm = a.camera_focal_mm
            if a.camera_height_delta is not None:
                cx, cy, cz = g.camera_position
                g.camera_position = (cx, cy, max(0.2, cz + a.camera_height_delta))

    return g


def render_scene(
    graph: SceneGraph, output_dir: Path = Path("outputs/latest")
) -> tuple[SceneGraph, Path, Path]:
    return _render_scene(graph, output_dir)