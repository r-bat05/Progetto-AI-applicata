"""Differenze leggibili tra due SceneGraph (funzione pura)."""
from __future__ import annotations

from typing import Optional

from ...contracts import SceneGraph, SceneObject

EPS = 1e-3


def _vec(values) -> str:
    return "(" + ", ".join(f"{v:.2f}" for v in values) + ")"


def _moved(a, b) -> bool:
    return any(abs(x - y) > EPS for x, y in zip(a, b))


def _relations(obj: SceneObject) -> list[str]:
    return sorted(f"{r.relation} {r.target_id}" for r in obj.spatial_relations)


def _object_changes(old: SceneObject, new: SceneObject) -> list[str]:
    changes = []
    if _moved(old.position, new.position):
        delta = [n - o for o, n in zip(old.position, new.position)]
        changes.append(f"spostato di {_vec(delta)} m")
    if _moved(old.rotation_deg, new.rotation_deg):
        changes.append(f"rotazione {_vec(old.rotation_deg)} → {_vec(new.rotation_deg)}°")
    if abs(old.scale - new.scale) > EPS:
        changes.append(f"scala {old.scale:g} → {new.scale:g}")
    if old.material_preset != new.material_preset:
        changes.append(f"materiale {old.material_preset or 'originale'} → "
                       f"{new.material_preset or 'originale'}")
    if _relations(old) != _relations(new):
        changes.append("relazioni: " + (", ".join(_relations(new)) or "nessuna"))
    return changes


def diff_graphs(before: Optional[SceneGraph], after: Optional[SceneGraph]) -> list[dict]:
    """[{kind: added|removed|changed, text}]. Lista vuota se manca uno dei due grafi."""
    if before is None or after is None:
        return []
    out: list[dict] = []

    def add(kind: str, text: str) -> None:
        out.append({"kind": kind, "text": text})

    old = {o.id: o for o in before.objects}
    new = {o.id: o for o in after.objects}
    for key, obj in new.items():
        if key not in old:
            add("added", f"{key} ({obj.description}) in {_vec(obj.position)}")
        elif changes := _object_changes(old[key], obj):
            add("changed", f"{key}: " + "; ".join(changes))
    for key in old.keys() - new.keys():
        add("removed", key)
    if before.lighting_preset != after.lighting_preset:
        add("changed", f"luce: {before.lighting_preset} → {after.lighting_preset}")
    if abs(before.camera_focal_mm - after.camera_focal_mm) > EPS:
        add("changed", f"focale: {before.camera_focal_mm:g} → {after.camera_focal_mm:g} mm")
    for name, a, b in (("posizione camera", before.camera_position, after.camera_position),
                       ("bersaglio camera", before.camera_target, after.camera_target)):
        if _moved(a, b):
            add("changed", f"{name}: {_vec(a)} → {_vec(b)}")
    if before.flythrough_keyframes != after.flythrough_keyframes:
        add("changed", f"flythrough: {len(after.flythrough_keyframes)} keyframe")
    return out
