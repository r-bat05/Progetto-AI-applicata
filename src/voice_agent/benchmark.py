"""Suite di comandi (IT/EN) su una scena fissa: misura JSON validi e correttezza semantica.
  uv run python -m src.voice_agent.benchmark
Ogni 'expect' deve essere soddisfatta da almeno un'azione. Chiavi speciali:
  rel=(relazione, target|None)  _sign=±1  _lt=valore massimo  _present=True (campo presente)"""
import json
import time

from src.contracts import SceneGraph, SceneObject, SpatialRelation
from src.voice_agent.api import plan_from_voice, reset_session


def make_graph() -> SceneGraph:
    return SceneGraph(scene_id="benchmark", objects=[
        SceneObject(id="desk_01", description="wooden desk", position=(0, 0, 0),
                    bbox_size=(1.4, 0.7, 0.75)),
        SceneObject(id="lamp_01", description="brass desk lamp", position=(0.2, 0, 0.75),
                    bbox_size=(0.2, 0.2, 0.4),
                    spatial_relations=[SpatialRelation(relation="on_top_of", target_id="desk_01")]),
    ])


def MV(rel, tgt=None, obj="lamp_01"):
    return {"op": "move_relative", "object_id": obj, "rel": (rel, tgt)}


def ADD(rel, tgt):
    return {"op": "add_object", "rel": (rel, tgt)}


def CAM(**kw):
    return {"op": "set_camera", **kw}


SUITE = [
    ("sposta la lampada a sinistra", [MV("left_of")]),
    ("metti la lampada a destra della scrivania", [MV("right_of", "desk_01")]),
    ("metti la lampada sopra la scrivania", [MV("on_top_of", "desk_01")]),
    ("metti la lampada dietro la scrivania", [MV("behind", "desk_01")]),
    ("aggiungi una sedia di legno davanti alla scrivania", [ADD("in_front_of", "desk_01")]),
    ("aggiungi un tappeto", [{"op": "add_object"}]),
    ("togli la lampada", [{"op": "remove_object", "object_id": "lamp_01"}]),
    ("rimuovi la scrivania", [{"op": "remove_object", "object_id": "desk_01"}]),
    ("camera più bassa", [CAM(camera_height_delta_sign=-1)]),
    ("camera più alta", [CAM(camera_height_delta_sign=1)]),
    ("obiettivo 35 mm", [CAM(camera_focal_mm=35)]),
    ("usa un obiettivo da 50 mm", [CAM(camera_focal_mm=50)]),
    ("avvicina la camera", [CAM(camera_distance_factor_lt=1)]),
    ("ruota la camera di 90 gradi attorno alla scena", [CAM(camera_orbit_deg_present=True)]),
    ("luce del tramonto", [{"op": "set_light", "lighting_preset": "evening_warm"}]),
    ("fai notte", [{"op": "set_light", "lighting_preset": "night"}]),
    ("luce del mattino", [{"op": "set_light", "lighting_preset": "morning_sun"}]),
    ("add a plant next to the desk", [ADD("next_to", "desk_01")]),
    ("move the lamp to the right", [MV("right_of")]),
    ("metti la lampada vicino alla scrivania", [MV("next_to", "desk_01")]),
    ("aggiungi un libro sopra la scrivania", [ADD("on_top_of", "desk_01")]),
    ("togli la lampada e aggiungi una pianta vicino alla scrivania",
     [{"op": "remove_object", "object_id": "lamp_01"}, ADD("next_to", "desk_01")]),
    ("camera più bassa, obiettivo 35 mm",
     [CAM(camera_height_delta_sign=-1), CAM(camera_focal_mm=35)]),
    ("fai la scrivania in legno di noce",
     [{"op": "set_material", "object_id": "desk_01", "material_preset": "walnut_wood"}]),
    ("la lampada in ottone",
     [{"op": "set_material", "object_id": "lamp_01", "material_preset": "brushed_brass"}]),
    ("sposta la lampada di 20 centimetri a destra",
     [{"op": "transform_object", "object_id": "lamp_01", "position_delta_present": True}]),
    ("ingrandisci la lampada del 50%",
     [{"op": "transform_object", "object_id": "lamp_01", "scale_factor": 1.5}]),
    ("fai un giro attorno alla scena",
     [{"op": "animate_camera", "flythrough_preset": "orbit"}]),
]


def _match(action: dict, exp: dict) -> bool:
    for k, v in exp.items():
        if k == "rel":
            rel, tgt = v
            if not any(r["relation"] == rel and (tgt is None or r["target_id"] == tgt)
                       for r in action.get("relations", [])):
                return False
        elif k.endswith("_present"):
            if (action.get(k[:-8]) is not None) != v:
                return False
        elif k.endswith("_sign"):
            val = action.get(k[:-5])
            if val is None or (val > 0) != (v > 0):
                return False
        elif k.endswith("_lt"):
            val = action.get(k[:-3])
            if val is None or not val < v:
                return False
        elif action.get(k) != v:
            return False
    return True


def main() -> None:
    graph = make_graph()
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
        acts = [a.model_dump(exclude_none=True, exclude={"relations"} if not a.relations else set())
                for a in plan.actions]
        good = bool(acts) and all(any(_match(a, e) for a in acts) for e in expects)
        ok += good
        print(f"[{'OK  ' if good else 'FAIL'}] {cmd!r} -> {json.dumps(acts, ensure_ascii=False)}")
    n = len(SUITE)
    print(f"\nRisposte ottenute: {valid}/{n} | corrette: {ok}/{n} | latenza media: "
          f"{sum(times) / max(len(times), 1):.1f}s")


if __name__ == "__main__":
    main()
