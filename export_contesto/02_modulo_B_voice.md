## `src/tests/__init__.py`
```py

```

## `src/tests/test_voice_agent.py`
````py
import json

from src.contracts import SceneGraph, SceneObject, SpatialRelation, VLMFeedback
from src.voice_agent import api
from src.voice_agent.benchmark import SUITE, _match, make_graph
from src.voice_agent.planner import (Session, build_plan, check_actions, extract_json,
                                     fix_action, plan_command)
from src.voice_agent.prompts import LIGHTING_PRESETS, SYSTEM_PROMPT

GRAPH = make_graph()          # desk_01 + lamp_01 (on_top_of desk_01)


def J(*actions, t="x"):
    return json.dumps({"transcript": t, "actions": list(actions)})


LEFT = {"op": "move_relative", "object_id": "lamp_01",
        "relations": [{"relation": "left_of", "target_id": "desk_01"}]}


def fake(*responses):
    calls = []

    def llm(messages):
        calls.append(messages)
        return responses[min(len(calls) - 1, len(responses) - 1)]
    llm.calls = calls
    return llm


def test_vocabulary_comes_from_contract():
    assert "evening_warm" in LIGHTING_PRESETS and "walnut_wood" in SYSTEM_PROMPT
    assert "animate_camera" in SYSTEM_PROMPT and "{" + "lights}" not in SYSTEM_PROMPT


def test_extract_json_strips_think_and_fences():
    raw = "<think>ragiono...</think>\n```json\n" + J(LEFT) + "\n```"
    assert extract_json(raw)["actions"][0]["op"] == "move_relative"


def test_fix_legacy_flat_relation_and_missing_target_and_nulls():
    objs = {o.id: o for o in GRAPH.objects}
    d = fix_action({"op": "move_relative", "object_id": "lamp_01", "relation": "left_of",
                    "description": None, "boh": 1}, set(objs), objs)
    assert d["relations"] == [{"relation": "left_of", "target_id": "desk_01"}]
    assert "boh" not in d and "description" not in d


def test_add_object_id_generated_and_deduped():
    acts, errs = check_actions([{"op": "add_object", "object_id": "lamp_01", "description": "desk lamp"},
                                {"op": "add_object", "description": "wooden chair"}], GRAPH)
    assert errs == [] and [a.object_id for a in acts] == ["lamp_02", "chair_01"]


def test_errors_are_reported_with_original_index():
    acts, errs = check_actions([
        LEFT,
        {"op": "remove_object", "object_id": "ghost"},
        {"op": "set_material", "object_id": "desk_01"},          # manca material_preset (contratto)
        {"op": "set_camera"},                                    # vuota (semantica)
        {"op": "transform_object", "object_id": "lamp_01"},      # nessun delta
        {"op": "set_light", "lighting_preset": "disco"},         # preset inesistente
    ], GRAPH)
    assert len(acts) == 1
    assert [e.split(" ")[1] for e in errs] == ["1", "2", "3", "4", "5"]


def test_new_object_usable_as_target_in_same_plan():
    acts, errs = check_actions([
        {"op": "add_object", "object_id": "chair_01", "description": "chair"},
        {"op": "move_relative", "object_id": "lamp_01",
         "relations": [{"relation": "next_to", "target_id": "chair_01"}]}], GRAPH)
    assert errs == [] and len(acts) == 2


def test_removed_object_cannot_be_target():
    _, errs = check_actions([{"op": "remove_object", "object_id": "desk_01"},
                             {"op": "move_relative", "object_id": "lamp_01",
                              "relations": [{"relation": "next_to", "target_id": "desk_01"}]}], GRAPH)
    assert len(errs) == 1


def test_build_plan_keeps_valid_actions_when_some_fail():
    plan, errs = build_plan(J(LEFT, {"op": "remove_object", "object_id": "ghost"}), GRAPH)
    assert len(plan.actions) == 1 and len(errs) == 1


def test_retry_with_errors_then_success():
    bad = J({"op": "move_relative", "object_id": "lampada",
             "relations": [{"relation": "left_of", "target_id": "desk_01"}]})
    llm = fake(bad, J(LEFT))
    plan = plan_command(GRAPH, "sposta la lampada a sinistra", llm=llm)
    assert len(llm.calls) == 2 and plan.actions[0].object_id == "lamp_01"
    assert "lampada" in llm.calls[1][-1]["content"]          # gli errori tornano all'LLM


def test_garbage_json_retries_then_empty_plan():
    plan = plan_command(GRAPH, "boh", llm=fake("non è json"), max_retries=1)
    assert plan.actions == []


def test_partial_plan_kept_after_retries():
    plan = plan_command(GRAPH, "x", llm=fake(J(LEFT, {"op": "remove_object", "object_id": "ghost"})),
                        max_retries=1)
    assert [a.op for a in plan.actions] == ["move_relative"]


def test_empty_actions_is_valid_for_non_commands():
    llm = fake(J())
    assert plan_command(GRAPH, "che ore sono?", llm=llm).actions == [] and len(llm.calls) == 1


def test_feedback_and_history_in_prompt():
    llm = fake(J(LEFT))
    s = Session()
    s.add("aggiungi una lampada", build_plan(J(LEFT), GRAPH)[0])
    fb = VLMFeedback(is_valid=False, failed_relations=["lamp_01 on_top_of desk_01"], fix_suggestion="alzala")
    plan_command(GRAPH, "metti la lampada sopra la scrivania", fb, s, llm=llm)
    user = llm.calls[0][1]["content"]
    assert "ERRORE DAL VERIFICATORE" in user and "CRONOLOGIA" in user and "alzala" in user
    assert "move_relative lamp_01 left_of:desk_01" in user


def test_api_text_and_session(monkeypatch):
    seen = []

    def llm(messages):
        seen.append(messages[1]["content"])
        return J(LEFT)
    monkeypatch.setattr("src.voice_agent.planner._ollama_json", llm)
    api.reset_session()
    p = api.plan_from_voice("sposta la lampada a sinistra", GRAPH)
    assert p.transcript == "sposta la lampada a sinistra"
    api.plan_from_voice("ancora un po'", GRAPH)
    assert "CRONOLOGIA" in seen[1] and "CRONOLOGIA" not in seen[0]
    api.plan_from_voice("ancora un po'", GRAPH, VLMFeedback(is_valid=False))  # retry VLM: sostituisce
    assert len(api._sessions[GRAPH.scene_id].turns) == 2


def test_benchmark_expectations_are_consistent():
    """Un piano 'ideale' scritto a mano deve soddisfare le attese (verifica il matcher)."""
    ideal = {"sposta la lampada a sinistra": LEFT}
    cmd, expects = SUITE[0]
    assert all(_match(ideal[cmd] | {"relations": ideal[cmd]["relations"]}, e) for e in expects)
    assert not _match({"op": "set_camera", "camera_height_delta": 0.5}, {"op": "set_camera", "camera_height_delta_sign": -1})
````

## `src/voice_agent/__init__.py`
```py

```

## `src/voice_agent/api.py`
```py
"""MEMBRO 2 - API ufficiale del modulo (firma in src/interfaces.py)."""
from pathlib import Path
from typing import Optional, Union

from src.contracts import SceneActionPlan, SceneGraph, VLMFeedback
from src.voice_agent.planner import Session, plan_command

AUDIO_EXT = (".wav", ".mp3", ".m4a", ".flac", ".ogg")
_sessions: dict[str, Session] = {}   # una memoria multi-turno per scena


def reset_session(scene_id: Optional[str] = None) -> None:
    if scene_id is None:
        _sessions.clear()
    else:
        _sessions.pop(scene_id, None)


def _is_audio(command: Union[Path, str]) -> bool:
    return str(command).lower().endswith(AUDIO_EXT) and Path(command).exists()


def plan_from_voice(command: Union[Path, str], graph: SceneGraph,
                    feedback: Optional[VLMFeedback] = None) -> SceneActionPlan:
    """command: path audio (.wav...) oppure testo già trascritto.
    Se `feedback` non è valido (ciclo VLM) il turno viene ripianificato e sostituisce
    l'ultimo nella cronologia."""
    if _is_audio(command):
        from src.voice_agent.stt import transcribe
        text = transcribe(Path(command))
    else:
        text = str(command).strip()
    session = _sessions.setdefault(graph.scene_id, Session())
    plan = plan_command(graph, text, feedback, session)
    plan.transcript = text
    session.add(text, plan, replace=feedback is not None)
    return plan
```

## `src/voice_agent/benchmark.py`
```py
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
```

## `src/voice_agent/cli.py`
```py
"""Prova interattiva dell'agente (senza Blender).
  uv run python -m src.voice_agent.cli                       # scrivi comandi
  uv run python -m src.voice_agent.cli --wav comando.wav
  uv run python -m src.voice_agent.cli --mic 6               # registra 6 s (uv sync --extra voice)
"""
import argparse
from pathlib import Path

from src.contracts import SceneGraph
from src.voice_agent.api import plan_from_voice


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="mocks/sample_scene_graph.json")
    ap.add_argument("--wav")
    ap.add_argument("--mic", type=float, help="secondi di registrazione")
    args = ap.parse_args()
    graph = SceneGraph.model_validate_json(Path(args.scene).read_text())

    def run(cmd):
        try:
            plan = plan_from_voice(cmd, graph)
        except Exception as e:  # noqa: BLE001
            print(f"Errore: {e}\n(Ollama è acceso? `ollama serve`, modello scaricato?)")
            return
        print(f"> {plan.transcript}\n{plan.model_dump_json(indent=2, exclude_none=True)}")

    if args.wav:
        run(Path(args.wav))
    elif args.mic:
        from src.voice_agent.stt import record_wav
        print("Parla ora...")
        run(record_wav(Path("runs/_mic.wav"), args.mic))
    else:
        while True:
            try:
                cmd = input("comando (invio per uscire)> ").strip()
            except EOFError:
                break
            if not cmd:
                break
            run(cmd)


if __name__ == "__main__":
    main()
```

## `src/voice_agent/planner.py`
````py
"""Agente pianificatore: (SceneGraph, comando, feedback VLM) -> SceneActionPlan.
Non apre mai Blender.

Pipeline: prompt -> LLM (JSON schema) -> estrazione JSON -> per OGNI azione:
  fix (correzioni banali) -> validazione del contratto (Pydantic) -> controlli semantici
  (id esistenti, valori sensati) -> se ci sono errori, retry con gli errori -> piano valido."""
from __future__ import annotations

import json
import logging
import re
from collections import deque
from typing import Callable, Optional

from pydantic import ValidationError

from src.contracts import Action, SceneActionPlan, SceneGraph, SceneObject, VLMFeedback
from src.voice_agent.prompts import SYSTEM_PROMPT

log = logging.getLogger(__name__)
LLM = Callable[[list[dict]], str]
_ACTION_FIELDS = set(Action.model_fields)


# ---------------------------------------------------------------- LLM
def _ollama_json(messages: list[dict]) -> str:
    from src.llm_client import MODEL, client
    r = client.chat.completions.create(
        model=MODEL, temperature=0, messages=messages,
        response_format={"type": "json_schema",
                         "json_schema": {"name": "SceneActionPlan",
                                         "schema": SceneActionPlan.model_json_schema()}},
    )
    return r.choices[0].message.content or ""


# ---------------------------------------------------------------- memoria multi-turno
def summarize(plan: SceneActionPlan) -> str:
    if not plan.actions:
        return "nessuna azione"
    out = []
    for a in plan.actions:
        rels = ",".join(f"{r.relation}:{r.target_id}" for r in a.relations)
        out.append(" ".join(x for x in (a.op, a.object_id, rels, a.lighting_preset,
                                        a.material_preset, a.flythrough_preset) if x))
    return "; ".join(out)


class Session:
    """Ultimi N turni (comando -> azioni) per frasi come "ancora un po'" o "come prima"."""

    def __init__(self, max_turns: int = 6):
        self.turns: deque[tuple[str, str]] = deque(maxlen=max_turns)

    def add(self, command: str, plan: SceneActionPlan, replace: bool = False) -> None:
        if replace and self.turns:
            self.turns.pop()
        self.turns.append((command, summarize(plan)))

    def render(self) -> str:
        return "\n".join(f"- \"{c}\" -> {s}" for c, s in self.turns)


# ---------------------------------------------------------------- parsing
_THINK = re.compile(r"<think>.*?</think>", re.S)


def extract_json(raw: str) -> dict:
    txt = _THINK.sub("", raw).strip()
    txt = re.sub(r"^```(?:json)?|```$", "", txt, flags=re.M).strip()
    i, j = txt.find("{"), txt.rfind("}")
    if i == -1 or j < i:
        raise ValueError("nessun JSON trovato nella risposta")
    try:
        data = json.loads(txt[i:j + 1])
    except json.JSONDecodeError as e:
        raise ValueError(f"JSON non valido: {e}") from e
    if not isinstance(data, dict):
        raise ValueError("la risposta deve essere un oggetto JSON")
    return data


# ---------------------------------------------------------------- correzioni banali
def _slug(text: str) -> str:
    words = re.findall(r"[a-z]+", text.lower())
    return words[-1] if words else "obj"


def fix_action(raw: dict, ids: set[str], objs: dict[str, SceneObject]) -> dict:
    """Corregge gli errori più comuni dei modelli piccoli, senza richiamare l'LLM."""
    d = {k: v for k, v in raw.items() if v is not None}
    # vecchio formato piatto: relation/target_id -> relations=[{...}]
    if "relation" in d and "relations" not in d:
        rel = {"relation": d.pop("relation")}
        if d.get("target_id"):
            rel["target_id"] = d["target_id"]
        d["relations"] = [rel]
    d.pop("target_id", None)
    rels = d.get("relations")
    if isinstance(rels, dict):
        rels = [rels]
    if isinstance(rels, list):
        cur = objs.get(d.get("object_id") or "")
        default_t = cur.spatial_relations[0].target_id if cur and cur.spatial_relations else None
        fixed = []
        for r in rels:
            if isinstance(r, dict):
                r = {k: v for k, v in r.items() if v is not None}
                if "target_id" not in r and default_t:       # "a sinistra" senza target
                    r["target_id"] = default_t
            fixed.append(r)
        d["relations"] = fixed
    d = {k: v for k, v in d.items() if k in _ACTION_FIELDS}  # il contratto vieta campi extra
    if d.get("op") == "add_object":
        oid = d.get("object_id") or f"{_slug(d.get('description') or '')}_01"
        if oid in ids:                                        # id duplicato -> rinomina
            stem, n = re.sub(r"_\d+$", "", oid), 1
            while f"{stem}_{n:02d}" in ids:
                n += 1
            oid = f"{stem}_{n:02d}"
        d["object_id"] = oid
    return d


# ---------------------------------------------------------------- controlli semantici
def semantic_errors(a: Action, ids: set[str]) -> list[str]:
    """Quello che lo schema non può garantire: id esistenti e valori sensati."""
    errs: list[str] = []

    def check_relations() -> None:
        for r in a.relations:
            if r.target_id not in ids:
                errs.append(f"target_id '{r.target_id}' non esiste nella scena")
            elif r.target_id == a.object_id:
                errs.append("un oggetto non può essere in relazione con se stesso")

    if a.op == "add_object":
        check_relations()
    elif a.op in ("remove_object", "move_relative", "transform_object", "set_material"):
        if a.object_id not in ids:
            errs.append(f"object_id '{a.object_id}' non esiste nella scena")
        if a.op == "move_relative":
            check_relations()
        if a.op == "transform_object":
            if a.position_delta is None and a.rotation_delta_deg is None and a.scale_factor is None:
                errs.append("serve almeno uno tra position_delta, rotation_delta_deg, scale_factor")
            if a.position_delta and max(abs(x) for x in a.position_delta) > 10:
                errs.append("position_delta fuori range (max 10 m)")
            if a.scale_factor is not None and not 0.05 <= a.scale_factor <= 20:
                errs.append("scale_factor fuori range (0.05-20)")
    elif a.op == "set_camera":
        if all(v is None for v in (a.camera_focal_mm, a.camera_height_delta,
                                   a.camera_distance_factor, a.camera_orbit_deg)):
            errs.append("serve almeno uno tra camera_focal_mm, camera_height_delta, "
                        "camera_distance_factor, camera_orbit_deg")
        if a.camera_focal_mm is not None and not 8 <= a.camera_focal_mm <= 300:
            errs.append("camera_focal_mm fuori range (8-300)")
        if a.camera_height_delta is not None and abs(a.camera_height_delta) > 10:
            errs.append("camera_height_delta fuori range (±10 m)")
        if a.camera_distance_factor is not None and not 0.1 <= a.camera_distance_factor <= 5:
            errs.append("camera_distance_factor fuori range (0.1-5)")
        if a.camera_orbit_deg is not None and abs(a.camera_orbit_deg) > 360:
            errs.append("camera_orbit_deg fuori range (±360)")
    return errs


def _fmt(e: ValidationError) -> str:
    return "; ".join(f"{'.'.join(str(p) for p in x['loc']) or 'azione'}: {x['msg']}"
                     for x in e.errors()[:4])


def check_actions(raw_actions: list, graph: SceneGraph) -> tuple[list[Action], list[str]]:
    """Valida le azioni IN ORDINE (un oggetto aggiunto prima può essere target dopo).
    Ritorna (azioni valide, messaggi di errore con l'indice originale)."""
    objs = {o.id: o for o in graph.objects}
    ids = set(objs)
    ok: list[Action] = []
    errors: list[str] = []
    for i, raw in enumerate(raw_actions):
        if not isinstance(raw, dict):
            errors.append(f"azione {i}: deve essere un oggetto JSON")
            continue
        try:
            a = Action.model_validate(fix_action(raw, ids, objs))
        except ValidationError as e:
            errors.append(f"azione {i} ({raw.get('op')}): {_fmt(e)}")
            continue
        errs = semantic_errors(a, ids)
        if errs:
            errors += [f"azione {i} ({a.op}): {m}" for m in errs]
            continue
        if a.op == "add_object":
            ids.add(a.object_id)
        elif a.op == "remove_object":
            ids.discard(a.object_id)
        ok.append(a)
    return ok, errors


def build_plan(raw: str, graph: SceneGraph) -> tuple[SceneActionPlan, list[str]]:
    data = extract_json(raw)
    actions = data.get("actions")
    if not isinstance(actions, list):
        raise ValueError("manca il campo 'actions' (lista)")
    ok, errors = check_actions(actions, graph)
    return SceneActionPlan(transcript=str(data.get("transcript") or ""), actions=ok), errors


# ---------------------------------------------------------------- prompt
def _compact_graph(graph: SceneGraph) -> str:
    return json.dumps(
        graph.model_dump(mode="json", exclude_none=True,
                         exclude={"flythrough_keyframes": True,
                                  "objects": {"__all__": {"mesh_path"}}}),
        ensure_ascii=False)


def build_messages(graph: SceneGraph, command: str, feedback: Optional[VLMFeedback] = None,
                   session: Optional[Session] = None) -> list[dict]:
    parts = [f"SCENA ATTUALE:\n{_compact_graph(graph)}"]
    if session and session.turns:
        parts.append(f"CRONOLOGIA:\n{session.render()}")
    if feedback is not None and not feedback.is_valid:
        parts.append("ERRORE DAL VERIFICATORE VISIVO (il render non rispetta la richiesta):\n"
                     + feedback.model_dump_json())
    parts.append(f"COMANDO: {command}")
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "\n\n".join(parts)}]


# ---------------------------------------------------------------- entry point
def plan_command(graph: SceneGraph, command: str, feedback: Optional[VLMFeedback] = None,
                 session: Optional[Session] = None, max_retries: int = 2,
                 llm: Optional[LLM] = None) -> SceneActionPlan:
    llm = llm or _ollama_json
    messages = build_messages(graph, command, feedback, session)
    best: Optional[SceneActionPlan] = None
    for attempt in range(max_retries + 1):
        raw = llm(messages)
        try:
            plan, errors = build_plan(raw, graph)
        except ValueError as e:
            errors = [str(e)]
        else:
            if not errors:
                return plan
            if best is None or len(plan.actions) >= len(best.actions):
                best = plan                       # tengo il tentativo con più azioni valide
        log.info("tentativo %d non valido: %s", attempt, errors)
        messages = messages + [
            {"role": "assistant", "content": raw},
            {"role": "user", "content": "Il piano non è valido:\n- " + "\n- ".join(errors)
             + "\nRispondi di nuovo con il piano corretto (solo JSON)."}]
    if best is None:
        return SceneActionPlan(transcript=command, actions=[])
    log.warning("piano ancora con errori dopo i retry: tengo solo le azioni valide")
    return best
````

## `src/voice_agent/prompts.py`
```py
"""Prompt di sistema dell'agente.
I vocabolari (relazioni, luci, materiali, flythrough) sono LETTI da src/contracts.py:
se il contratto cambia, il prompt si aggiorna da solo."""
from typing import get_args

from src.contracts import FlythroughPreset, LightingPreset, MaterialPreset, Relation

RELATIONS = list(get_args(Relation))
LIGHTING_PRESETS = list(get_args(LightingPreset))
MATERIAL_PRESETS = list(get_args(MaterialPreset))
FLYTHROUGH_PRESETS = list(get_args(FlythroughPreset))

SYSTEM_PROMPT = """Sei l'agente che modifica una scena 3D in Blender a partire da comandi vocali
(italiano o inglese). Ricevi la SCENA ATTUALE (JSON), eventuale CRONOLOGIA dei comandi precedenti,
eventuale ERRORE DAL VERIFICATORE VISIVO e il COMANDO dell'utente.
Rispondi SOLO con un JSON {"transcript": "...", "actions": [...]}, niente altro testo.

AZIONI (campo "op") e campi da usare:
- add_object: object_id nuovo (formato nome_01, es. "chair_01"), description IN INGLESE (es. "wooden chair"),
  opzionali relations e material_preset.
- remove_object: object_id esistente.
- move_relative: object_id esistente + relations (sostituiscono le relazioni attuali dell'oggetto).
- transform_object: object_id + almeno uno tra position_delta [x,y,z] in metri, rotation_delta_deg [x,y,z],
  scale_factor (moltiplicatore, es. 1.5 = +50%). Per spostamenti di una distanza precisa.
- set_material: object_id + material_preset.
- set_light: lighting_preset.
- set_camera: uno o più tra camera_focal_mm (obiettivo in mm), camera_height_delta (metri, negativo = più bassa),
  camera_distance_factor (<1 = più vicina, >1 = più lontana), camera_orbit_deg (gradi attorno alla scena,
  positivo = antiorario visto dall'alto).
- animate_camera: flythrough_preset (movimento di camera animato, per "fai un giro", "avvicinati lentamente"...).

"relations" è una lista di oggetti {"relation": ..., "target_id": ...} (offset_m si omette).

VOCABOLARIO (usa SOLO questi valori)
- relation: {relations}
- lighting_preset: {lights}
- material_preset: {materials}
- flythrough_preset: {flys}

REGOLE
1. NON inventare coordinate: per posizionare usa relazioni spaziali (Blender calcola le coordinate).
   Usa transform_object con position_delta solo se l'utente dà una distanza ("di 20 cm").
2. Assi riferiti al MONDO, non alla camera: destra = +X, sinistra = -X, davanti = -Y, dietro = +Y.
3. Usa solo id presenti nella scena (o id nuovi che aggiungi tu nello stesso piano).
4. Se il comando non dice rispetto a cosa spostare ("sposta la lampada a sinistra"), usa come target_id
   quello della prima relazione attuale dell'oggetto; se non ne ha, usa l'oggetto più grande.
5. "camera più bassa/alta" => camera_height_delta -0.5 / +0.5. "obiettivo 35 mm" => camera_focal_mm 35.
   "avvicina/allontana la camera" => camera_distance_factor 0.7 / 1.4.
6. Luci: "mattino" => morning_sun, "mezzogiorno" => midday, "tramonto/sera" => evening_warm, "notte" => night.
7. Un comando può dare più azioni. Se non è un comando per la scena, rispondi con "actions": [].
8. Se c'è un ERRORE DAL VERIFICATORE, correggi il piano per soddisfare la richiesta originale,
   usando relazioni semantiche (es. on_top_of) e non coordinate.
9. "transcript" = il comando dell'utente copiato.

ESEMPI
Comando: "metti la lampada sopra la scrivania"
{"transcript":"metti la lampada sopra la scrivania","actions":[{"op":"move_relative","object_id":"lamp_01","relations":[{"relation":"on_top_of","target_id":"desk_01"}]}]}
Comando: "aggiungi una sedia di legno davanti alla scrivania"
{"transcript":"aggiungi una sedia di legno davanti alla scrivania","actions":[{"op":"add_object","object_id":"chair_01","description":"wooden chair","relations":[{"relation":"in_front_of","target_id":"desk_01"}]}]}
Comando: "camera più bassa, obiettivo 35 mm"
{"transcript":"camera più bassa, obiettivo 35 mm","actions":[{"op":"set_camera","camera_height_delta":-0.5,"camera_focal_mm":35}]}
Comando: "fai la scrivania in legno di noce"
{"transcript":"fai la scrivania in legno di noce","actions":[{"op":"set_material","object_id":"desk_01","material_preset":"walnut_wood"}]}
Comando: "sposta la lampada di 20 centimetri a destra"
{"transcript":"sposta la lampada di 20 centimetri a destra","actions":[{"op":"transform_object","object_id":"lamp_01","position_delta":[0.2,0,0]}]}
Comando: "fai un giro attorno alla stanza"
{"transcript":"fai un giro attorno alla stanza","actions":[{"op":"animate_camera","flythrough_preset":"orbit"}]}
""".replace("{relations}", ", ".join(RELATIONS)).replace("{lights}", ", ".join(LIGHTING_PRESETS)) \
   .replace("{materials}", ", ".join(MATERIAL_PRESETS)).replace("{flys}", ", ".join(FLYTHROUGH_PRESETS))
```

## `src/voice_agent/README.md`
````md
# Modulo B - Interfaccia vocale e agente pianificatore

Pipeline: audio -> `stt.py` (faster-whisper, CPU int8) -> `planner.py` (Ollama, JSON schema) -> `SceneActionPlan`.
Non apre mai Blender: legge il `SceneGraph` e decide come modificarlo.

| File | Cosa fa |
|---|---|
| `api.py` | `plan_from_voice(command, graph, feedback)`: funzione ufficiale. Accetta .wav o testo, memoria multi-turno per scena. |
| `planner.py` | Prompt, chiamata LLM, estrazione JSON, **fix** delle azioni (relations, target mancante, id duplicati), **validazione** (contratto Pydantic + id esistenti + valori sensati), retry con gli errori. |
| `prompts.py` | Prompt di sistema. Relazioni, luci, materiali e flythrough sono **letti da `contracts.py`**: se il contratto cambia, il prompt si aggiorna da solo. |
| `stt.py` | `transcribe()` e `record_wav()`. |
| `cli.py` | Prova interattiva senza Blender. |
| `benchmark.py` | 28 comandi (IT/EN, tutte le 8 azioni): risposte ottenute, correttezza, latenza. |

## Uso
```bash
uv sync --extra voice
ollama pull qwen3-vl:8b
uv run pytest                                        # 15 test, senza Ollama
uv run python -m src.voice_agent.cli                 # scrivi i comandi
uv run python -m src.voice_agent.cli --wav cmd.wav   # da audio
uv run python -m src.voice_agent.benchmark           # 28 comandi
```
Opzioni `.env`: `WHISPER_MODEL` (default `small`), `LLM_MODEL`, `LLM_BASE_URL`.
````

## `src/voice_agent/stt.py`
```py
"""Speech-to-text locale con faster-whisper (CPU, int8: 0 VRAM, lascia la GPU a Blender/Ollama).
Installazione: uv sync --extra voice"""
import os
import wave
from pathlib import Path
from typing import Optional

_model = None


def _get_model():
    global _model
    if _model is None:
        from faster_whisper import WhisperModel  # import lazy: serve solo con audio
        _model = WhisperModel(os.getenv("WHISPER_MODEL", "small"),
                              device="cpu", compute_type="int8")
    return _model


def transcribe(audio_path: Path, language: Optional[str] = None) -> str:
    """language=None => rilevamento automatico (italiano/inglese)."""
    segments, _info = _get_model().transcribe(
        str(audio_path), language=language, vad_filter=True, beam_size=5)
    return " ".join(s.text.strip() for s in segments).strip()


def record_wav(path: Path, seconds: float = 6.0, samplerate: int = 16000) -> Path:
    """Registra dal microfono (serve `sounddevice`, extra `voice`)."""
    import sounddevice as sd
    data = sd.rec(int(seconds * samplerate), samplerate=samplerate, channels=1, dtype="int16")
    sd.wait()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(samplerate)
        w.writeframes(data.tobytes())
    return path
```
