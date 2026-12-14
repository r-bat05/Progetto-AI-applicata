"""Suite di 20 comandi (IT/EN) sul mock_scene_graph: misura JSON validi e correttezza semantica.
  uv run python -m src.voice_agent.benchmark
Ogni 'expect' deve essere soddisfatta da almeno un'azione; chiavi *_sign controllano il segno."""
import json
import time
from pathlib import Path

from src.contracts import SceneGraph
from src.voice_agent.api import plan_from_voice, reset_session

MV = lambda rel, tgt=None, obj="lamp_01": {"op": "move_relative", "object_id": obj, "relation": rel,
                                          **({"target_id": tgt} if tgt else {})}  # noqa: E731
ADD = lambda rel, tgt: {"op": "add_object", "relation": rel, "target_id": tgt}  # noqa: E731

SUITE = [
    ("sposta la lampada a sinistra", [MV("left_of")]),
    ("metti la lampada a destra della scrivania", [MV("right_of", "desk_01")]),
    ("metti la lampada sopra la scrivania", [MV("on_top_of", "desk_01")]),
    ("aggiungi una sedia di legno davanti alla scrivania", [ADD("in_front_of", "desk_01")]),
    ("aggiungi un tappeto", [{"op": "add_object"}]),
    ("togli la lampada", [{"op": "remove_object", "object_id": "lamp_01"}]),
    ("rimuovi la scrivania", [{"op": "remove_object", "object_id": "desk_01"}]),
    ("camera più bassa", [{"op": "set_camera", "camera_height_delta_sign": -1}]),
    ("camera più alta", [{"op": "set_camera", "camera_height_delta_sign": 1}]),
    ("obiettivo 35 mm", [{"op": "set_camera", "camera_focal_mm": 35}]),
    ("usa un obiettivo da 50 mm", [{"op": "set_camera", "camera_focal_mm": 50}]),
    ("luce del tramonto", [{"op": "set_light", "lighting_preset": "sunset"}]),
    ("fai notte", [{"op": "set_light", "lighting_preset": "night"}]),
    ("luce del mattino", [{"op": "set_light", "lighting_preset": "morning_sun"}]),
    ("add a plant next to the desk", [ADD("next_to", "desk_01")]),
    ("move the lamp to the right", [MV("right_of")]),
    ("metti la lampada vicino alla scrivania", [MV("next_to", "desk_01")]),
    ("aggiungi un libro sopra la scrivania", [ADD("on_top_of", "desk_01")]),
    ("togli la lampada e aggiungi una pianta vicino alla scrivania",
     [{"op": "remove_object", "object_id": "lamp_01"}, ADD("next_to", "desk_01")]),
    ("camera più bassa, obiettivo 35 mm",
     [{"op": "set_camera", "camera_height_delta_sign": -1}, {"op": "set_camera", "camera_focal_mm": 35}]),
]


def _match(action: dict, exp: dict) -> bool:
    for k, v in exp.items():
        if k.endswith("_sign"):
            val = action.get(k[:-5])
            if val is None or (val > 0) != (v > 0):
                return False
        elif action.get(k) != v:
            return False
    return True


def main() -> None:
    graph = SceneGraph.model_validate_json(Path("mocks/sample_scene_graph.json").read_text())
    ok = valid = 0
    times = []
    for cmd, expects in SUITE:
        reset_session()                      # ogni comando è indipendente
        t0 = time.time()
        try:
            plan = plan_from_voice(cmd, graph)
            valid += 1
        except Exception as e:  # noqa: BLE001
            print(f"[ERR ] {cmd!r}: {e}")
            continue
        times.append(time.time() - t0)
        acts = [a.model_dump(exclude_none=True) for a in plan.actions]
        good = all(any(_match(a, e) for a in acts) for e in expects)
        ok += good
        print(f"[{'OK  ' if good else 'FAIL'}] {cmd!r} -> {json.dumps(acts, ensure_ascii=False)}")
    n = len(SUITE)
    print(f"\nJSON validi: {valid}/{n} | corretti: {ok}/{n} | latenza media: "
          f"{sum(times) / max(len(times), 1):.1f}s")


if __name__ == "__main__":
    main()
