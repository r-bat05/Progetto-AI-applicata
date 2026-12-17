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
