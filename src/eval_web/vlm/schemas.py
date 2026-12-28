"""Schema INTERNO della risposta del VLM (non fa parte di contracts.py).

L'ordine dei campi conta: con l'output vincolato il modello li genera in
sequenza, quindi descrive e motiva PRIMA di emettere il verdetto.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, field_validator


def _normalize(value):
    return value.strip().lower().replace(" ", "_") if isinstance(value, str) else value


class ObjectCheck(BaseModel):
    object_id: str
    visibility: Literal["visible", "partial", "not_visible"]

    _norm = field_validator("visibility", mode="before")(_normalize)


class RelationCheck(BaseModel):
    check_id: str
    reason: str
    verdict: Literal["yes", "no", "unclear"]

    _norm = field_validator("verdict", mode="before")(_normalize)


class VLMJudgement(BaseModel):
    scene_description: str
    objects: list[ObjectCheck]
    relations: list[RelationCheck]
    requested_objects_not_seen: list[str]
