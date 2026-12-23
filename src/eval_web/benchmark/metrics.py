"""Metriche del benchmark: log RunLog di un batch -> confronto con/senza ciclo VLM.

Struttura attesa:  <batch>/<baseline|verified>/<scene_id>/log.jsonl  (+ <batch>/batch.json)
La metrica principale (RSR) usa il grafo dell'ultimo tentativo del turno finale.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

from ...contracts import RunLog
from ..vlm.calibration import _cell, _scores
from ..vlm.judge import SKIPPED_PREFIX
from .batch_files import STATUS_FILE, read_status
from .geometry_eval import STATUSES, GeoTol, TurnEval, evaluate_turn
from .schema import BenchmarkScene, load_dataset

MODES = ("baseline", "verified")
CATEGORIES = ("base", "spatial", "multiturn")
_REPEAT = re.compile(r"-r(\d+)$")


@dataclass
class RunEval:
    """Una scena eseguita una volta in una modalita'."""
    scene_id: str
    category: str
    trap: bool
    mode: str
    repeat: int
    completed: bool                 # tutti i turni arrivati in fondo
    turns: list[TurnEval]
    final: TurnEval
    attempts_per_turn: list[int]
    duration_s: float
    vlm_calls: int
    vlm_skipped: int                # verify_render senza risposta del VLM (fail-open)
    vlm_matrix: list[int]           # [tp, fp, fn, tn], positivo = "scena sbagliata"
    assets: dict[str, int]
    render_path: Optional[str]

    @property
    def success(self) -> bool:
        return self.completed and self.final.relations_ok

    @property
    def full_success(self) -> bool:
        return self.completed and self.final.full_ok


def evaluate_run(scene: BenchmarkScene, logs: list[RunLog], mode: str, repeat: int = 1,
                 completed: bool = True, tol: GeoTol = GeoTol()) -> RunEval:
    """logs: le righe di una sola esecuzione, in ordine. Vuoti o parziali = scena fallita."""
    by_turn: dict[int, list[RunLog]] = {}
    for entry in logs:
        if not 1 <= entry.turn <= len(scene.turns):
            raise ValueError(f"{scene.scene_id}: turno {entry.turn} non previsto dal dataset")
        by_turn.setdefault(entry.turn, []).append(entry)
    completed = (completed and len(by_turn) == len(scene.turns)
                 and by_turn[len(scene.turns)][-1].graph_after is not None)     # render fallito

    turns: list[TurnEval] = []
    previous = None
    matrix = [0, 0, 0, 0]
    calls = skipped = 0
    for turn in sorted(by_turn):
        for row in by_turn[turn]:
            feedback = row.vlm_feedback
            if feedback is None:
                continue
            if feedback.fix_suggestion.startswith(SKIPPED_PREFIX):
                skipped += 1
                continue
            calls += 1
            # il VLM giudica oggetti e relazioni, non luce/focale/materiali
            truth = evaluate_turn(scene, turn, row.graph_after, previous, tol)
            matrix[_cell(not (truth.relations_ok and truth.objects_ok), not feedback.is_valid)] += 1
        graph = by_turn[turn][-1].graph_after
        turns.append(evaluate_turn(scene, turn, graph, previous, tol))
        previous = graph or previous

    final = turns[-1] if completed else evaluate_turn(scene, len(scene.turns), None, tol=tol)
    return RunEval(
        scene_id=scene.scene_id, category=scene.category, trap=scene.trap, mode=mode, repeat=repeat,
        completed=completed, turns=turns, final=final,
        attempts_per_turn=[len(by_turn[t]) for t in sorted(by_turn)],
        duration_s=round(sum(e.duration_s for e in logs), 2),
        vlm_calls=calls, vlm_skipped=skipped, vlm_matrix=matrix,
        assets=dict(Counter(a.source for e in logs for a in e.assets)),
        render_path=logs[-1].render_path if logs else None,
    )


def read_log(path: Path, mode: str) -> dict[str, list[RunLog]]:
    """run_id -> righe. Se una esecuzione e' stata ripetuta nello stesso file vale l'ultima."""
    runs: dict[str, list[RunLog]] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            entry = RunLog.model_validate_json(line)
        except ValueError as exc:
            raise ValueError(f"{path}, riga {number}: log non valido ({exc})") from exc
        if entry.verification_enabled != (mode == "verified"):
            raise ValueError(f"{path}, riga {number}: verification_enabled non coerente con '{mode}'")
        if entry.turn == 1 and entry.attempt == 0:
            runs[entry.run_id] = []
        runs.setdefault(entry.run_id, []).append(entry)
    return runs


def load_batch(batch_dir: Path, tol: GeoTol = GeoTol()) -> list[RunEval]:
    """Valuta tutte le esecuzioni. Una cartella di scena senza log conta come fallita."""
    batch = Path(batch_dir)
    scenes = {s.scene_id: s for s in load_dataset().scenes}
    results: list[RunEval] = []
    for mode in MODES:
        # se il runner ha scritto status.jsonl, e' completa solo un'esecuzione segnata 'done'
        status_path = batch / mode / STATUS_FILE
        status = read_status(status_path)
        for folder in sorted(p for p in (batch / mode).glob("*") if p.is_dir()):
            scene = scenes.get(folder.name)
            if scene is None:
                raise ValueError(f"{folder}: scena non presente nel dataset")
            log_path = folder / "log.jsonl"
            runs = read_log(log_path, mode) if log_path.exists() else {}
            for run_id, logs in (runs or {"": []}).items():
                match = _REPEAT.search(run_id)
                done = not status_path.exists() or status.get(run_id, {}).get("status") == "done"
                results.append(evaluate_run(scene, logs, mode, int(match[1]) if match else 1,
                                            completed=done, tol=tol))
    if not results:
        raise ValueError(f"nessuna esecuzione trovata in {batch}")
    return results


def _ratio(part: float, whole: float) -> Optional[float]:
    return part / whole if whole else None


def aggregate(runs: list[RunEval]) -> dict:
    relations = [r for run in runs for r in run.final.relations]
    status = Counter(r.status for r in relations)
    per_turn = [n for run in runs for n in run.attempts_per_turn]
    assets = sum((Counter(run.assets) for run in runs), Counter())
    total_s = sum(run.duration_s for run in runs)

    def outcomes(name: str) -> dict:
        items = [o for run in runs for o in getattr(run.final, name)]
        return {"expected": len(items), "ok": sum(o.ok for o in items)}

    return {
        "runs": len(runs),
        "incomplete": sum(not r.completed for r in runs),
        "relations": {"expected": len(relations), **{s: status[s] for s in STATUSES}},
        # le relazioni non valutabili restano nel denominatore: stima prudente
        "rsr": _ratio(status["satisfied"], len(relations)),
        "scene_success": _ratio(sum(r.success for r in runs), len(runs)),
        "full_success": _ratio(sum(r.full_success for r in runs), len(runs)),
        "objects_present": outcomes("present"),
        "objects_absent": outcomes("absent"),
        "state": outcomes("state"),
        "collisions": sum(len(r.final.collisions) for r in runs),
        "floating": sum(len(r.final.floating) for r in runs),
        "extra_objects": sum(len(r.final.extra_objects) for r in runs),
        "assets": dict(assets),
        "mock_share": _ratio(assets["mock"], sum(assets.values())),
        "turns": len(per_turn),
        "attempts_per_turn": _ratio(sum(per_turn), len(per_turn)),
        "attempts_histogram": {str(k): v for k, v in sorted(Counter(per_turn).items())},
        "total_s": round(total_s, 2),
        "seconds_per_turn": _ratio(total_s, len(per_turn)),
        "vlm_calls": sum(r.vlm_calls for r in runs),
        "vlm_skipped": sum(r.vlm_skipped for r in runs),
    }


def mcnemar_exact(only_first: int, only_second: int) -> float:
    """p-value esatto (binomiale, due code) sulle coppie discordanti."""
    n = only_first + only_second
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(only_first, only_second) + 1))
    return min(1.0, 2 * tail / 2 ** n)


def paired(runs: list[RunEval]) -> dict:
    """Confronto scena per scena. Con piu' ripetizioni, riuscita = successo nella maggioranza."""
    by_scene: dict[str, dict[str, list[bool]]] = {}
    for run in runs:
        by_scene.setdefault(run.scene_id, {}).setdefault(run.mode, []).append(run.success)

    groups: dict[str, list[str]] = {k: [] for k in
                                    ("recovered", "worsened", "both_ok", "both_failed", "unpaired")}
    for scene_id, modes in sorted(by_scene.items()):
        if set(modes) != set(MODES):
            groups["unpaired"].append(scene_id)
            continue
        base, ver = (sum(modes[m]) * 2 > len(modes[m]) for m in MODES)
        key = ("both_ok" if base and ver else "recovered" if ver else
               "worsened" if base else "both_failed")
        groups[key].append(scene_id)
    return {**groups,
            "mcnemar_p": mcnemar_exact(len(groups["recovered"]), len(groups["worsened"]))}


def build_report(batch_dir: Path, tol: GeoTol = GeoTol()) -> dict:
    """Tutto cio' che va in results.json (letto poi dalla dashboard)."""
    runs = load_batch(batch_dir, tol)
    info_path = Path(batch_dir) / "batch.json"
    info = json.loads(info_path.read_text(encoding="utf-8-sig")) if info_path.exists() else {}

    def per_mode(subset: list[RunEval]) -> dict:
        groups = {m: [r for r in subset if r.mode == m] for m in MODES}
        return {m: aggregate(g) for m, g in groups.items() if g}

    repeats = sorted({r.repeat for r in runs})
    detection = [sum(cells) for cells in zip(*(r.vlm_matrix for r in runs))]
    return {
        "batch": info,
        "tolerances": asdict(tol),
        "summary": per_mode(runs),
        "by_category": {c: per_mode([r for r in runs if r.category == c])
                        for c in CATEGORIES if any(r.category == c for r in runs)},
        "trap_scenes": per_mode([r for r in runs if r.trap]),
        "rsr_per_repeat": {str(k): {m: a["rsr"] for m, a in
                                    per_mode([r for r in runs if r.repeat == k]).items()}
                           for k in repeats},
        "paired": paired(runs),
        "vlm_detection": _scores(*detection),
        "runs": [{**asdict(r), "success": r.success, "full_success": r.full_success}
                 for r in runs],
    }
