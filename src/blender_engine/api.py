from pathlib import Path
from ..contracts import SceneActionPlan, SceneGraph, SceneObject
from .engine import render_scene as _render_scene


def apply_plan(graph: SceneGraph, plan: SceneActionPlan, resolver) -> SceneGraph:
    g = graph.model_copy(deep=True)
    for a in plan.actions:
        if a.op == "add_object" and a.object_id:
            res = resolver(a.description or a.object_id)
            g.objects.append(
                SceneObject(
                    id=a.object_id,
                    description=a.description or "",
                    mesh_path=res.mesh_path,
                )
            )
        elif a.op == "remove_object":
            g.objects = [o for o in g.objects if o.id != a.object_id]
    return g


def render_scene(
    graph: SceneGraph, output_dir: Path = Path("outputs/latest")
) -> tuple[SceneGraph, Path, Path]:
    return _render_scene(graph, output_dir)