"""Traduce le relazioni dagli assi del MONDO a cio' che si vede nell'immagine.

contracts.py definisce destra=+X, sinistra=-X, davanti=-Y, dietro=+Y; il VLM
pero' vede il render: con la camera ruotata "left_of" puo' apparire a destra,
piu' vicino o piu' lontano. Il calcolo e' deterministico, non lo si chiede al VLM.
"""
from __future__ import annotations

import math

from ...contracts import Relation, Vec3

WORLD_DIRECTION: dict[str, tuple[float, float]] = {
    "left_of": (-1.0, 0.0),
    "right_of": (1.0, 0.0),
    "in_front_of": (0.0, -1.0),
    "behind": (0.0, 1.0),
}
_DIAGONAL_MIN = 0.5          # entrambe le componenti > 0.5: vista a ~30-60 gradi
_TOP_DOWN_DEG = 70.0         # oltre questa elevazione la profondita' si legge in verticale


def camera_axes(position: Vec3, target: Vec3) -> tuple[tuple[float, float], tuple[float, float], float]:
    """-> (avanti_xy, destra_xy, elevazione in gradi) della camera."""
    dx, dy = target[0] - position[0], target[1] - position[1]
    horizontal = math.hypot(dx, dy)
    elevation = math.degrees(math.atan2(position[2] - target[2], horizontal))
    # camera perfettamente zenitale: Blender tiene +Y verso l'alto dell'immagine
    forward = (dx / horizontal, dy / horizontal) if horizontal > 1e-6 else (0.0, 1.0)
    return forward, (forward[1], -forward[0]), elevation


def describe_relation(relation: Relation, subject: str, target: str,
                      position: Vec3, camera_target: Vec3) -> str:
    """Affermazione in inglese da verificare sull'immagine."""
    if relation == "on_top_of":
        return (f"{subject} rests on top of {target}: it is supported by its upper surface, "
                "not beside it and not on the floor")
    if relation == "next_to":
        return (f"{subject} is beside {target} and close to it, on the same supporting surface "
                "(neither one is stacked on the other)")

    forward, right, elevation = camera_axes(position, camera_target)
    d = WORLD_DIRECTION[relation]
    across = d[0] * right[0] + d[1] * right[1]
    depth = d[0] * forward[0] + d[1] * forward[1]
    side = "RIGHT" if across > 0 else "LEFT"
    if elevation >= _TOP_DOWN_DEG:
        deep = "HIGHER in the image than" if depth > 0 else "LOWER in the image than"
    else:
        deep = "FARTHER from the camera than" if depth > 0 else "CLOSER to the camera than"

    if min(abs(across), abs(depth)) > _DIAGONAL_MIN:
        return (f"seen in the image, {subject} is diagonally placed: to the {side} of {target} "
                f"and also {deep} {target}")
    if abs(across) >= abs(depth):
        return f"seen in the image, {subject} is to the {side} of {target}"
    return f"{subject} is {deep} {target}"
