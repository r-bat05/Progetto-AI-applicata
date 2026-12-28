"""Schema e validatore del dataset di benchmark (ground-truth).

La ground-truth usa LABEL (es. "lamp"), non id: gli id li sceglie il Modulo B.
L'aggancio label -> oggetto del grafo avviene tramite `keywords` (in inglese), confrontate
con il nome principale di descrizione o id (vedi geometry_eval.match_objects).
`expect` e' CUMULATIVO: elenca tutto cio' che deve valere dopo quel turno.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Literal, Optional

from pydantic import Field

from ...contracts import Contract, LightingPreset, MaterialPreset, Relation
from ..paths import MODULE_DIR

DATASET_PATH = MODULE_DIR / "benchmark" / "scenes_30.json"

Category = Literal["base", "spatial", "multiturn"]
CATEGORY_COUNTS = {"base": 8, "spatial": 12, "multiturn": 10}
MIN_FINAL_RELATIONS = 80
_LATERAL = ("left_of", "right_of", "in_front_of", "behind", "next_to")


class GTObject(Contract):
    label: str
    keywords: list[str] = Field(min_length=1)


class ExpectedRelation(Contract):
    subject: str
    relation: Relation
    target: str


class StateCheck(Contract):
    lighting_preset: Optional[LightingPreset] = None
    camera_focal_mm: Optional[float] = None
    camera_height: Optional[Literal["lower", "higher"]] = None  # rispetto al turno precedente
    materials: dict[str, MaterialPreset] = Field(default_factory=dict)


class Expect(Contract):
    objects_present: list[str]
    objects_absent: list[str] = Field(default_factory=list)
    relations: list[ExpectedRelation] = Field(default_factory=list)
    state: StateCheck = Field(default_factory=StateCheck)


class TurnSpec(Contract):
    command: str
    expect: Expect


class BenchmarkScene(Contract):
    scene_id: str
    category: Category
    trap: bool = False          # formulazione linguistica insidiosa
    notes: str = ""
    objects: list[GTObject]
    turns: list[TurnSpec] = Field(min_length=1)

    @property
    def final(self) -> Expect:
        return self.turns[-1].expect


class Dataset(Contract):
    version: int
    scenes: list[BenchmarkScene]


def _connected(nodes: set[str], edges: list[tuple[str, str]]) -> bool:
    if len(nodes) < 2:
        return True
    reached, frontier = set(), [next(iter(nodes))]
    while frontier:
        n = frontier.pop()
        if n in reached:
            continue
        reached.add(n)
        frontier += [b if a == n else a for a, b in edges if n in (a, b)]
    return nodes <= reached


def _has_cycle(edges: list[tuple[str, str]]) -> bool:
    graph: dict[str, list[str]] = {}
    for a, b in edges:
        graph.setdefault(a, []).append(b)

    def visit(n: str, stack: set[str]) -> bool:
        if n in stack:
            return True
        return any(visit(m, stack | {n}) for m in graph.get(n, []))

    return any(visit(n, set()) for n in graph)


def _check_turn(scene: BenchmarkScene, i: int, labels: set[str]) -> list[str]:
    exp = scene.turns[i].expect
    where = f"{scene.scene_id} turno {i + 1}"
    errors: list[str] = []
    present, absent = set(exp.objects_present), set(exp.objects_absent)
    for name in present | absent | set(exp.state.materials):
        if name not in labels:
            errors.append(f"{where}: label non dichiarata '{name}'")
    if present & absent:
        errors.append(f"{where}: label sia presente sia assente {sorted(present & absent)}")
    if set(exp.state.materials) - present:
        errors.append(f"{where}: materiale richiesto su oggetto non presente")
    if i == 0 and exp.state.camera_height:
        errors.append(f"{where}: camera_height richiede un turno precedente")

    triples = [(r.subject, r.relation, r.target) for r in exp.relations]
    if len(triples) != len(set(triples)):
        errors.append(f"{where}: relazioni duplicate")
    for s, rel, t in triples:
        if s == t:
            errors.append(f"{where}: auto-relazione su '{s}'")
        if s not in present or t not in present:
            errors.append(f"{where}: relazione '{s} {rel} {t}' con oggetto non presente")

    # Due oggetti diversi nella stessa posizione laterale si compenetrerebbero.
    # (next_to e right_of producono la stessa posizione nel Modulo A)
    slots = Counter(("right_of" if r == "next_to" else r, t)
                    for _, r, t in triples if r in _LATERAL)
    errors += [f"{where}: piu' oggetti in '{r} {t}'" for (r, t), n in slots.items() if n > 1]

    on_top = [(s, t) for s, r, t in triples if r == "on_top_of"]
    lateral = [(s, t) for s, r, t in triples if r in _LATERAL]
    if _has_cycle(on_top):
        errors.append(f"{where}: ciclo di on_top_of")
    supports: dict[str, set[str]] = {}
    for s, t in on_top:
        supports.setdefault(t, set()).add(s)
    for t, siblings in supports.items():
        if not _connected(siblings, [e for e in lateral if set(e) <= siblings]):
            errors.append(f"{where}: oggetti su '{t}' senza relazione laterale tra loro")
    if not _connected(present, on_top + lateral):
        errors.append(f"{where}: oggetti senza alcuna relazione che li colleghi")
    return errors


def validate_dataset(ds: Dataset) -> list[str]:
    """Ritorna la lista degli errori (vuota = dataset coerente)."""
    errors: list[str] = []
    ids = [s.scene_id for s in ds.scenes]
    if ids != [f"S{i:02d}" for i in range(1, len(ids) + 1)]:
        errors.append("scene_id non progressivi (S01, S02, ...)")
    counts = Counter(s.category for s in ds.scenes)
    if dict(counts) != CATEGORY_COUNTS:
        errors.append(f"categorie attese {CATEGORY_COUNTS}, trovate {dict(counts)}")

    for scene in ds.scenes:
        sid = scene.scene_id
        labels = [o.label for o in scene.objects]
        if len(labels) != len(set(labels)):
            errors.append(f"{sid}: label ripetute")
        keywords = [(o.label, k) for o in scene.objects for k in o.keywords]
        for label, k in keywords:
            if k != k.lower().strip():
                errors.append(f"{sid}: keyword non normalizzata '{k}'")
            errors += [f"{sid}: keyword ambigue '{k}' ({label}) / '{k2}' ({l2})"
                       for l2, k2 in keywords
                       if l2 != label and k2.split()[-len(k.split()):] == k.split()]
        for i in range(len(scene.turns)):
            errors += _check_turn(scene, i, set(labels))

        n_turns, n_obj = len(scene.turns), len(scene.objects)
        n_rel = len(scene.final.relations)
        if scene.category == "base" and not (n_turns == 1 and 2 <= n_obj <= 3 and 1 <= n_rel <= 2):
            errors.append(f"{sid}: fuori dai limiti 'base'")
        if scene.category == "spatial" and not (n_turns == 1 and 3 <= n_obj <= 5 and 3 <= n_rel <= 5):
            errors.append(f"{sid}: fuori dai limiti 'spatial'")
        if scene.category == "multiturn" and not 2 <= n_turns <= 3:
            errors.append(f"{sid}: fuori dai limiti 'multiturn'")

    total = sum(len(s.final.relations) for s in ds.scenes)
    if total < MIN_FINAL_RELATIONS:
        errors.append(f"relazioni finali {total} < {MIN_FINAL_RELATIONS}")
    return errors


def load_dataset(path: Path = DATASET_PATH) -> Dataset:
    ds = Dataset.model_validate_json(Path(path).read_text(encoding="utf-8"))
    errors = validate_dataset(ds)
    if errors:
        raise ValueError("dataset non valido:\n- " + "\n- ".join(errors))
    return ds
