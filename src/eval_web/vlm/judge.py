"""Giudice VLM: chiamata al modello e conversione in VLMFeedback.

Configurazione (.env, tutte facoltative):
  VLM_MODEL             modello con visione (default: LLM_MODEL). Deve leggere immagini!
  VLM_TIMEOUT_S         secondi per tentativo (default 240)
  VLM_REASONING_EFFORT  default "none" (disattiva il thinking su Ollama); vuoto = non inviato
  VLM_UNCLEAR_POLICY    "pass" (default) o "fail"
  VLM_MIN_INTERVAL_S    pausa minima tra due chiamate (default 0; utile con le API gratuite)
"""
from __future__ import annotations

import base64
import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal, Optional

from ...contracts import Relation, SceneGraph, SceneObject, VLMFeedback
from .camera_geometry import describe_relation
from .prompts import build_messages
from .schemas import VLMJudgement

log = logging.getLogger(__name__)

# Se il VLM non risponde, verify_render non blocca la pipeline (is_valid=True) ma lo
# dichiara in fix_suggestion: i log del benchmark non vanno confusi con verifiche riuscite.
SKIPPED_PREFIX = "VERIFICATION_SKIPPED"
MAX_RETRIES = 2                       # risposta illeggibile o errore sconosciuto
RETRY_WAITS_S = (5, 10, 15, 25, 35)   # attese per errori transitori: rete, 408, 429, 5xx
MAX_WAIT_S = 60.0                     # tetto a un eventuale header retry-after
MAX_FIX_CHARS = 600
MAX_EXTRA_OBJECTS = 5

Chat = Callable[[list[dict], float], str]

_last_call_end: Optional[float] = None   # per VLM_MIN_INTERVAL_S

_AUDIO_SUFFIXES = (".wav", ".mp3", ".m4a", ".flac", ".ogg")
_REMOVAL = re.compile(r"\b(rimuov\w*|togli\w*|elimin\w*|cancell\w*|leva|remove\w*|delete\w*)\b", re.I)
_NOT_OBJECTS = {"room", "scene", "floor", "wall", "ground", "background", "image", "camera", "lens",
                "light", "lighting", "sunlight", "shadow", "study", "bedroom", "office"}


@dataclass(frozen=True)
class Check:
    check_id: str
    subject_id: str
    relation: Relation
    target_id: str

    @property
    def label(self) -> str:
        return f"{self.subject_id} {self.relation} {self.target_id}"


@dataclass
class JudgeOutcome:
    status: Literal["ok", "unavailable"]
    feedback: VLMFeedback
    judgement: Optional[VLMJudgement] = None
    error: str = ""
    duration_s: float = 0.0


def collect_checks(graph: SceneGraph) -> list[Check]:
    """Relazioni dichiarate nel grafo (target esistente, senza duplicati)."""
    ids = {o.id for o in graph.objects}
    seen: set[tuple[str, str, str]] = set()
    checks: list[Check] = []
    for obj in graph.objects:
        for rel in obj.spatial_relations:
            key = (obj.id, rel.relation, rel.target_id)
            if rel.target_id not in ids or rel.target_id == obj.id or key in seen:
                continue
            seen.add(key)
            checks.append(Check(f"R{len(checks) + 1}", *key))
    return checks


def _name(obj: SceneObject) -> str:
    return f"{obj.id} ({obj.description})"


def messages_for(image_url: str, user_prompt: str, graph: SceneGraph,
                 checks: list[Check]) -> list[dict]:
    by_id = {o.id: o for o in graph.objects}
    statements = [
        (c.check_id, describe_relation(c.relation, _name(by_id[c.subject_id]),
                                       _name(by_id[c.target_id]),
                                       graph.camera_position, graph.camera_target))
        for c in checks
    ]
    return build_messages(image_url, user_prompt,
                          [(o.id, o.description) for o in graph.objects], statements)


def image_data_url(path: Path) -> str:
    data = Path(path).read_bytes()
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    elif data.startswith(b"\xff\xd8\xff"):
        mime = "image/jpeg"
    else:
        raise ValueError(f"{path}: non e' un PNG o JPEG")
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def model_name() -> str:
    from ...llm_client import MODEL
    return os.getenv("VLM_MODEL") or MODEL


def _pace() -> None:
    """Distanzia le chiamate reali per non superare il limite di richieste al minuto."""
    if _last_call_end is None:
        return
    gap = float(os.getenv("VLM_MIN_INTERVAL_S", "0")) - (time.monotonic() - _last_call_end)
    if gap > 0:
        time.sleep(gap)


def _default_chat(messages: list[dict], temperature: float) -> str:
    _pace()
    try:
        return _request(messages, temperature)
    finally:
        global _last_call_end
        _last_call_end = time.monotonic()


def _request(messages: list[dict], temperature: float) -> str:
    """Usa il client condiviso (llm_client.client), con timeout e retry gestiti qui."""
    from openai import BadRequestError

    from ...llm_client import client

    api = client.with_options(timeout=float(os.getenv("VLM_TIMEOUT_S", "240")), max_retries=0)
    request = dict(
        model=model_name(), temperature=temperature, messages=messages,
        response_format={"type": "json_schema",
                         "json_schema": {"name": VLMJudgement.__name__,
                                         "schema": VLMJudgement.model_json_schema()}},
    )
    effort = os.getenv("VLM_REASONING_EFFORT", "none")
    if not effort:
        response = api.chat.completions.create(**request)
    else:
        try:
            response = api.chat.completions.create(**request,
                                                   extra_body={"reasoning_effort": effort})
        except BadRequestError as exc:
            if "reasoning" not in str(exc).lower() and "think" not in str(exc).lower():
                raise
            response = api.chat.completions.create(**request)  # provider senza il parametro
    return response.choices[0].message.content or ""


def parse_judgement(raw: str) -> VLMJudgement:
    """Tollera blocchi <think>, fence markdown e caratteri spuri attorno al JSON."""
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.S)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError(f"nessun JSON nella risposta: {raw[:120]!r}")
    return VLMJudgement.model_validate_json(text[start:end + 1])


def _is_fatal(exc: Exception) -> bool:
    """Errori che un nuovo tentativo non risolve (modello inesistente, chiave errata...)."""
    status = getattr(exc, "status_code", None)
    return isinstance(status, int) and 400 <= status < 500 and status not in (408, 429)


def _is_transient(exc: Exception) -> bool:
    """Errori che di solito passano aspettando (limite di richieste, server occupato, rete)."""
    from openai import APIConnectionError   # include APITimeoutError

    status = getattr(exc, "status_code", None)
    return (isinstance(exc, APIConnectionError)
            or (isinstance(status, int) and (status in (408, 429) or status >= 500)))


def _retry_delay(exc: Exception, wait: float) -> float:
    """L'attesa prevista, o quella chiesta dal server (retry-after) se piu' lunga."""
    response = getattr(exc, "response", None)
    header = response.headers.get("retry-after") if response is not None else None
    try:
        asked = float(header or 0)
    except ValueError:      # retry-after in formato data
        asked = 0.0
    return min(max(wait, asked), MAX_WAIT_S)


def _ask(chat: Chat, messages: list[dict]) -> VLMJudgement:
    """Chiama il VLM finche' risponde bene o i tentativi finiscono (in quel caso solleva)."""
    waits = iter(RETRY_WAITS_S)
    bad_answers = attempt = 0
    while True:
        attempt += 1
        try:
            # temperatura crescente solo per risposte illeggibili: a 0 si ripeterebbero identiche
            return parse_judgement(chat(messages, 0.2 * bad_answers))
        except Exception as exc:
            log.warning("VLM, tentativo %d fallito: %s: %s", attempt, type(exc).__name__, exc)
            if _is_fatal(exc):
                raise
            if _is_transient(exc):
                wait = next(waits, None)
                if wait is None:
                    raise
                delay = _retry_delay(exc, wait)
                log.warning("Errore transitorio: nuovo tentativo tra %.0f s", delay)
            else:
                bad_answers += 1
                if bad_answers > MAX_RETRIES:
                    raise
                delay = 1.0
            time.sleep(delay)


def _head_noun(text: str) -> str:
    """Nome principale di una descrizione inglese: "lamp with a shade" -> "lamp"."""
    head = re.split(r"\b(?:with|of|for|in|on|and)\b|,", text.lower())[0]
    words = re.findall(r"[a-z]+", head)
    return words[-1] if words else ""


def _singular(word: str) -> str:
    return word[:-1] if word.endswith("s") and not word.endswith("ss") else word


def _extra_objects(names: list[str], graph: SceneGraph, user_prompt: str) -> list[str]:
    """Oggetti richiesti ma assenti anche dal grafo (dimenticati dal pianificatore)."""
    if _REMOVAL.search(user_prompt):   # "togli la sedia": l'assenza e' voluta
        return []
    known = {_singular(_head_noun(o.description)) for o in graph.objects}
    known |= {_singular(_head_noun(o.id.replace("_", " "))) for o in graph.objects}
    result: list[str] = []
    for raw in names:
        name = " ".join(raw.lower().split())
        head = _head_noun(name)
        forms = {head, _singular(head)}
        if head and not forms & _NOT_OBJECTS and _singular(head) not in known and name not in result:
            result.append(name)
    return result[:MAX_EXTRA_OBJECTS]


def _fix_suggestion(graph: SceneGraph, hidden: list[str], extra: list[str],
                    failed: list[tuple[Check, str]]) -> str:
    by_id = {o.id: o for o in graph.objects}
    lines = [f"Requested object '{n}' is missing from the scene graph: add it with add_object."
             for n in extra]
    lines += [f"Object {_name(by_id[i])} is already in the graph but not visible: reposition it with "
              "move_relative or widen the view with set_camera camera_distance_factor 1.4. "
              "Do not add it again." for i in hidden]
    done: set[str] = set()
    for check, reason in failed:
        if check.subject_id in done:
            continue
        done.add(check.subject_id)
        broken = "; ".join(c.label for c, _ in failed if c.subject_id == check.subject_id)
        # move_relative SOSTITUISCE le relazioni: vanno rimandate tutte
        keep = ", ".join(f"{r.relation} {r.target_id}" for r in by_id[check.subject_id].spatial_relations)
        why = f" ({reason.strip()[:80]})" if reason.strip() else ""
        lines.append(f"Not satisfied: {broken}{why}. Use move_relative on {check.subject_id} "
                     f"with all its relations: [{keep}].")
    text = ""
    for line in lines:
        candidate = f"{text} {line}".strip()
        if len(candidate) > MAX_FIX_CHARS:
            break
        text = candidate
    return text or (lines[0][:MAX_FIX_CHARS] if lines else "")


def build_feedback(graph: SceneGraph, checks: list[Check], judgement: VLMJudgement,
                   user_prompt: str, unclear_policy: Optional[str] = None) -> VLMFeedback:
    """Funzione pura: verdetti del VLM -> VLMFeedback del contratto."""
    policy = unclear_policy or os.getenv("VLM_UNCLEAR_POLICY", "pass")
    rejected = {"no", "unclear"} if policy == "fail" else {"no"}

    visibility = {o.object_id: o.visibility for o in judgement.objects}
    hidden = [o.id for o in graph.objects if visibility.get(o.id) == "not_visible"]
    verdicts = {r.check_id.strip().upper(): r for r in judgement.relations}
    failed = [(c, verdicts[c.check_id].reason) for c in checks
              if c.check_id in verdicts and verdicts[c.check_id].verdict in rejected
              # se un estremo non si vede il problema e' gia' segnalato come oggetto mancante
              and c.subject_id not in hidden and c.target_id not in hidden]
    extra = _extra_objects(judgement.requested_objects_not_seen, graph, user_prompt)

    return VLMFeedback(
        is_valid=not (hidden or extra or failed),
        missing_objects=hidden + extra,
        failed_relations=[c.label for c, _ in failed],
        fix_suggestion=_fix_suggestion(graph, hidden, extra, failed),
    )


def evaluate_render(render_path: Path, user_prompt: str, graph: SceneGraph,
                    chat: Optional[Chat] = None) -> JudgeOutcome:
    """Come verify_render, ma riporta anche stato, verdetti grezzi e tempi. Non solleva."""
    started = time.monotonic()
    try:
        # main.py passa il comando grezzo: se e' un file audio il testo non e' disponibile
        prompt = "" if user_prompt.strip().lower().endswith(_AUDIO_SUFFIXES) else user_prompt
        checks = collect_checks(graph)
        messages = messages_for(image_data_url(render_path), prompt, graph, checks)
        judgement = _ask(chat or _default_chat, messages)
        return JudgeOutcome("ok", build_feedback(graph, checks, judgement, prompt),
                            judgement, duration_s=round(time.monotonic() - started, 2))
    except Exception as exc:  # VLM irraggiungibile, render mancante, client non configurato...
        error = f"{type(exc).__name__}: {exc}"

    log.error("Verifica saltata: %s", error)
    note = f"{SKIPPED_PREFIX}: {error}"[:MAX_FIX_CHARS]
    return JudgeOutcome("unavailable", VLMFeedback(is_valid=True, fix_suggestion=note),
                        error=error, duration_s=round(time.monotonic() - started, 2))
