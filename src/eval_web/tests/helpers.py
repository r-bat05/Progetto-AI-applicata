"""Utilita' di test: controllo geometrico indipendente e giudizi VLM costruiti a mano."""
import json

_AXES = {"left_of": (0, -1), "right_of": (0, 1), "in_front_of": (1, -1), "behind": (1, 1)}


def holds(relation, a_pos, a_size, b_pos, b_size) -> bool:
    delta = (a_pos[0] - b_pos[0], a_pos[1] - b_pos[1])
    if relation == "on_top_of":
        return (abs(a_pos[2] - (b_pos[2] + b_size[2])) <= 0.05
                and all(abs(delta[i]) <= b_size[i] / 2 for i in (0, 1)))
    if relation == "next_to":
        gap = [max(abs(delta[i]) - (a_size[i] + b_size[i]) / 2, 0) for i in (0, 1)]
        return (gap[0] ** 2 + gap[1] ** 2) ** 0.5 <= 0.6 and abs(a_pos[2] - b_pos[2]) <= 0.05
    axis, sign = _AXES[relation]
    return delta[axis] * sign > 0 and abs(delta[axis]) >= abs(delta[1 - axis])


def judgement(objects=None, relations=None, extra=()) -> str:
    """JSON come lo restituirebbe il VLM. objects: {id: visibility}; relations: {check_id: verdict}."""
    return json.dumps({
        "scene_description": "test",
        "objects": [{"object_id": k, "visibility": v} for k, v in (objects or {}).items()],
        "relations": [{"check_id": k, "reason": "seen beside it", "verdict": v}
                      for k, v in (relations or {}).items()],
        "requested_objects_not_seen": list(extra),
    })
