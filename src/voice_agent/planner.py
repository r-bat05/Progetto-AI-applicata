"""Agente pianificatore: (SceneGraph, comando, feedback VLM) -> SceneActionPlan.
Non apre mai Blender. Pipeline: prompt -> LLM (JSON schema) -> parse -> normalize -> validate
-> (retry con gli errori) -> piano valido."""
from __future__ import annotations

import json
import logging
import re
from collections import deque
from typing import Callable, Optional

from pydantic import ValidationError

from src.contracts import Action, SceneActionPlan, SceneGraph, VLMFeedback
from src.voice_agent.prompts import LIGHTING_PRESETS, SYSTEM_PROMPT

log = logging.getLogger(__name__)
LLM = Callable[[list[dict]], str]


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
    return "; ".join(" ".join(x for x in (a.op, a.object_id, a.relation, a.target_id,
                                          a.lighting_preset) if x) for a in plan.actions)


class Session:
    """Ultimi N turni (comando -> azioni) per risolvere "spostala ancora", "come prima"..."""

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


def parse_plan(raw: str) -> SceneActionPlan:
    txt = _THINK.sub("", raw).strip()
    txt = re.sub(r"^```(?:json)?|```$", "", txt, flags=re.M).strip()
    i, j = txt.find("{"), txt.rfind("}")
    if i == -1 or j < i:
        raise ValueError("nessun JSON trovato nella risposta")
    return SceneActionPlan.model_validate_json(txt[i:j + 1])


# ---------------------------------------------------------------- normalizzazione
def _slug(text: str) -> str:
    words = re.findall(r"[a-z]+", text.lower())
    return words[-1] if words else "obj"


def normalize_plan(plan: SceneActionPlan, graph: SceneGraph) -> SceneActionPlan:
    """Correzioni deterministiche di errori banali dell'LLM (meglio che rifare la chiamata)."""
    objs = {o.id: o for o in graph.objects}
    taken = set(objs)
    out: list[Action] = []
    for a in plan.actions:
        a = a.model_copy()
        if a.op == "add_object":
            if not a.object_id:
                a.object_id = f"{_slug(a.description or '')}_01"
            if a.object_id in taken:
                stem, n = re.sub(r"_\d+$", "", a.object_id), 1
                while f"{stem}_{n:02d}" in taken:
                    n += 1
                a.object_id = f"{stem}_{n:02d}"
            taken.add(a.object_id)
        elif a.op == "move_relative" and a.relation and not a.target_id:
            o = objs.get(a.object_id or "")
            if o and o.spatial_relation:
                a.target_id = o.spatial_relation.target_id
        elif a.op == "remove_object":
            taken.discard(a.object_id)
        out.append(a)
    return SceneActionPlan(transcript=plan.transcript, actions=out)


# ---------------------------------------------------------------- validazione
def validate_plan(plan: SceneActionPlan, graph: SceneGraph) -> list[tuple[int, str]]:
    """Ritorna [(indice_azione, messaggio)]. Lista vuota = piano valido."""
    ids = {o.id for o in graph.objects}
    errs: list[tuple[int, str]] = []
    for i, a in enumerate(plan.actions):
        mine: list[str] = []
        if a.op == "add_object":
            if not a.object_id:
                mine.append("manca object_id")
            elif a.object_id in ids:
                mine.append(f"object_id '{a.object_id}' esiste già")
            if not a.description:
                mine.append("manca description")
            if a.relation:
                if not a.target_id:
                    mine.append("manca target_id")
                elif a.target_id not in ids:
                    mine.append(f"target_id '{a.target_id}' non esiste nella scena")
            if not mine:
                ids.add(a.object_id)
        elif a.op == "remove_object":
            if a.object_id not in ids:
                mine.append(f"object_id '{a.object_id}' non esiste nella scena")
            else:
                ids.discard(a.object_id)
        elif a.op == "move_relative":
            if a.object_id not in ids:
                mine.append(f"object_id '{a.object_id}' non esiste nella scena")
            if not a.relation:
                mine.append("manca relation")
            if not a.target_id:
                mine.append("manca target_id")
            elif a.target_id not in ids:
                mine.append(f"target_id '{a.target_id}' non esiste nella scena")
            elif a.target_id == a.object_id:
                mine.append("target_id uguale a object_id")
        elif a.op == "set_light":
            if a.lighting_preset not in LIGHTING_PRESETS:
                mine.append(f"lighting_preset deve essere uno di {LIGHTING_PRESETS}")
        elif a.op == "set_camera":
            if a.camera_focal_mm is None and a.camera_height_delta is None:
                mine.append("serve camera_focal_mm o camera_height_delta")
            if a.camera_focal_mm is not None and not 8 <= a.camera_focal_mm <= 300:
                mine.append("camera_focal_mm fuori range (8-300)")
            if a.camera_height_delta is not None and abs(a.camera_height_delta) > 10:
                mine.append("camera_height_delta fuori range (±10 m)")
        errs += [(i, f"azione {i} ({a.op}): {m}") for m in mine]
    return errs


def _drop_invalid(plan: SceneActionPlan, graph: SceneGraph) -> SceneActionPlan:
    while True:
        errs = validate_plan(plan, graph)
        if not errs:
            return plan
        bad = {i for i, _ in errs}
        plan = SceneActionPlan(transcript=plan.transcript,
                               actions=[a for i, a in enumerate(plan.actions) if i not in bad])


# ---------------------------------------------------------------- prompt
def _compact_graph(graph: SceneGraph) -> str:
    return json.dumps(graph.model_dump(mode="json", exclude_none=True,
                                       exclude={"objects": {"__all__": {"mesh_path"}}}),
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
    plan: Optional[SceneActionPlan] = None
    errors: list[tuple[int, str]] = []
    for attempt in range(max_retries + 1):
        raw = llm(messages)
        try:
            plan = normalize_plan(parse_plan(raw), graph)
        except (ValidationError, ValueError) as e:
            plan, errors = None, [(-1, f"JSON non valido: {str(e)[:300]}")]
        else:
            errors = validate_plan(plan, graph)
            if not errors:
                return plan
        log.info("tentativo %d non valido: %s", attempt, [m for _, m in errors])
        messages = messages + [
            {"role": "assistant", "content": raw},
            {"role": "user", "content": "Il piano non è valido:\n- "
             + "\n- ".join(m for _, m in errors)
             + "\nRispondi di nuovo con il piano corretto (solo JSON)."}]
    if plan is None:
        return SceneActionPlan(transcript=command, actions=[])
    log.warning("piano ancora non valido dopo i retry, scarto le azioni errate: %s",
                [m for _, m in errors])
    return _drop_invalid(plan, graph)
