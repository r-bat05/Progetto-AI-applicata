"""Calibrazione del giudice VLM su render con verita' nota.

Classe positiva = "ERRORE": precision = quanti allarmi del VLM sono veri,
recall = quanti errori reali il VLM riesce a vedere.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

from pydantic import Field, model_validator

from ...contracts import Contract, Relation, SceneGraph
from ..paths import MODULE_DIR
from .judge import Chat, collect_checks, evaluate_render

CALIBRATION_DIR = MODULE_DIR / "fixtures" / "calibration"


class TruthRelation(Contract):
    subject: str
    relation: Relation
    target: str
    holds: bool


class CaseTruth(Contract):
    relations: list[TruthRelation] = Field(default_factory=list)
    missing_ids: list[str] = Field(default_factory=list)     # nel grafo ma non nel render
    missing_names: list[str] = Field(default_factory=list)   # richiesti ma nemmeno nel grafo

    @property
    def is_valid(self) -> bool:
        return (all(r.holds for r in self.relations)
                and not self.missing_ids and not self.missing_names)


class CalibrationCase(Contract):
    case_id: str
    image: str
    user_prompt: str
    graph: SceneGraph
    truth: CaseTruth

    @model_validator(mode="after")
    def _truth_matches_graph(self):
        declared = {c.label for c in collect_checks(self.graph)}
        labelled = {f"{r.subject} {r.relation} {r.target}" for r in self.truth.relations}
        if declared != labelled:
            raise ValueError(f"{self.case_id}: relazioni del grafo e verita' non coincidono")
        return self


class CalibrationSet(Contract):
    cases: list[CalibrationCase]


def _scores(tp: int, fp: int, fn: int, tn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None
    total = tp + fp + fn + tn
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall,
            "f1": f1, "accuracy": (tp + tn) / total if total else None}


def _cell(truth_error: bool, predicted_error: bool) -> int:
    """Indice nella matrice [tp, fp, fn, tn]."""
    return (0 if truth_error else 1) if predicted_error else (2 if truth_error else 3)


def run_calibration(path: Path, chat: Optional[Chat] = None,
                    progress: Callable[[str], None] = lambda _: None) -> dict:
    path = Path(path)
    cases = CalibrationSet.model_validate_json(path.read_text(encoding="utf-8")).cases
    relations, scenes = [0, 0, 0, 0], [0, 0, 0, 0]
    missing_expected = missing_found = false_missing = unclear = 0
    rows = []

    for case in cases:
        outcome = evaluate_render(path.parent / case.image, case.user_prompt, case.graph, chat=chat)
        fb, truth = outcome.feedback, case.truth
        row = {"case_id": case.case_id, "status": outcome.status, "expected_valid": truth.is_valid,
               "is_valid": fb.is_valid, "missing_objects": fb.missing_objects,
               "failed_relations": fb.failed_relations, "duration_s": outcome.duration_s,
               "error": outcome.error}
        if outcome.status == "ok":
            row["verdicts"] = [r.model_dump() for r in outcome.judgement.relations]
            unclear += sum(r.verdict == "unclear" for r in outcome.judgement.relations)
            scenes[_cell(not truth.is_valid, not fb.is_valid)] += 1

            flagged_ids = set(fb.missing_objects)
            for r in truth.relations:
                if r.subject in truth.missing_ids or r.target in truth.missing_ids:
                    continue        # errore di presenza, non di relazione
                label = f"{r.subject} {r.relation} {r.target}"
                flagged = label in fb.failed_relations or bool({r.subject, r.target} & flagged_ids)
                relations[_cell(not r.holds, flagged)] += 1

            # oggetti mancanti: per id (nel grafo) o per nome principale (fuori dal grafo)
            unmatched = list(fb.missing_objects)
            for expected in truth.missing_ids + truth.missing_names:
                missing_expected += 1
                head = expected.split()[-1]
                hit = next((m for m in unmatched if m == expected or head in m.split()), None)
                if hit is not None:
                    unmatched.remove(hit)
                    missing_found += 1
            false_missing += len(unmatched)
        rows.append(row)
        mark = "n/d" if outcome.status != "ok" else ("OK " if fb.is_valid == truth.is_valid else "ERR")
        progress(f"{case.case_id} {mark} atteso_valido={truth.is_valid} vlm_valido={fb.is_valid} "
                 f"{outcome.duration_s:.1f}s {outcome.error[:100]}")
        if outcome.status != "ok" and len(rows) == 1:
            progress("VLM non disponibile al primo caso: calibrazione interrotta.")
            break

    return {
        "n_cases": len(cases),
        "n_evaluated": sum(r["status"] == "ok" for r in rows),
        "relations": _scores(*relations),
        "scene_validity": _scores(*scenes),
        "missing_objects": {"expected": missing_expected, "found": missing_found,
                            "false_alarms": false_missing},
        "unclear_verdicts": unclear,
        "cases": rows,
    }
