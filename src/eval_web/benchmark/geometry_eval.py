"""Valutazione geometrica (oggettiva, senza VLM) di un grafo di scena contro la ground-truth.

Ogni oggetto e' ridotto alla sua AABB: position = centro della base, bbox_size = ingombro.
bbox_size e' gia' allineata agli assi del MONDO (il Modulo A la misura dopo aver applicato
rotazione e scala), quindi rotation_deg qui NON va riapplicata.
Le relazioni seguono gli assi del mondo di contracts.py, non il punto di vista della camera.
Si guarda dove stanno davvero gli oggetti: le spatial_relations dichiarate nel grafo sono ignorate.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Literal, Optional

from ...contracts import Relation, SceneGraph, SceneObject, Vec3
from .schema import BenchmarkScene, GTObject

Status = Literal["satisfied", "violated", "missing_object", "not_evaluable"]
STATUSES: tuple[Status, ...] = ("satisfied", "violated", "missing_object", "not_evaluable")

# asse (0 = x, 1 = y) e segno dello scarto soggetto - riferimento
_DIRECTIONS = {"left_of": (0, -1), "right_of": (0, 1), "in_front_of": (1, -1), "behind": (1, 1)}
# Parole dopo cui il nome principale e' finito. I composti col trattino ("built-in",
# "south-facing") restano interi.
_CLAUSE = re.compile(
    r"(?<![\w-])(?:with|in|on|onto|for|and|near|under|underneath|beneath|from|that|next|beside"
    r"|behind|between|by|facing|against|above|below|over|atop|inside|to|at|made\s+(?:of|out))"
    r"(?![\w-])|,")
_COLLECTIVES = {"stack", "pile", "set", "chest", "group", "row", "bunch", "pair", "collection"}


@dataclass(frozen=True)
class GeoTol:
    """Soglie del benchmark: vanno fissate PRIMA del run finale."""
    support_m: float = 0.05     # |base del soggetto - cima dell'appoggio|
    overlap_m: float = 0.02     # sovrapposizione tollerata tra due ingombri
    next_to_m: float = 0.60     # distanza massima nel piano per next_to
    focal_mm: float = 0.5
    height_m: float = 0.05      # variazione minima di quota per "camera piu' bassa/alta"
    eps: float = 1e-6           # solo per gli arrotondamenti in virgola mobile


@dataclass(frozen=True)
class Box:
    lo: Vec3
    hi: Vec3

    @classmethod
    def of(cls, obj: SceneObject) -> Optional["Box"]:
        if obj.bbox_size is None:
            return None
        (x, y, z), (w, d, h) = obj.position, obj.bbox_size
        return cls((x - w / 2, y - d / 2, z), (x + w / 2, y + d / 2, z + h))

    def center(self, axis: int) -> float:
        return (self.lo[axis] + self.hi[axis]) / 2

    def overlap(self, other: "Box", axis: int) -> float:
        """Lunghezza comune sull'asse; negativa = distanza tra i due."""
        return min(self.hi[axis], other.hi[axis]) - max(self.lo[axis], other.lo[axis])


def _footprint_overlap(a: Box, b: Box) -> float:
    """> 0 se le impronte a terra si intersecano (vale la penetrazione minore)."""
    return min(a.overlap(b, 0), a.overlap(b, 1))


def _rests_on(a: Box, b: Box, tol: GeoTol) -> bool:
    return (abs(a.lo[2] - b.hi[2]) <= tol.support_m + tol.eps
            and _footprint_overlap(a, b) > tol.eps)


def check_relation(relation: Relation, a: Box, b: Box, tol: GeoTol = GeoTol()) -> tuple[bool, str]:
    """"a <relation> b" -> (vera, spiegazione con i numeri)."""
    if relation == "on_top_of":
        gap = a.lo[2] - b.hi[2]
        inside = all(b.lo[i] - tol.eps <= a.center(i) <= b.hi[i] + tol.eps for i in (0, 1))
        ok = abs(gap) <= tol.support_m + tol.eps and inside
        return ok, (f"base - cima = {gap:+.3f} m (ammessi ±{tol.support_m}), "
                    f"centro {'dentro' if inside else 'FUORI'} l'impronta")

    # Relazioni nel piano: le impronte devono essere separate. Esclude sia le compenetrazioni
    # sia il soggetto rimasto sopra (o sospeso sopra) il riferimento.
    penetration = _footprint_overlap(a, b)
    clear = penetration <= tol.overlap_m + tol.eps
    note = "" if clear else f"; impronte sovrapposte di {penetration:.3f} m"
    if relation == "next_to":
        gap = math.hypot(max(-a.overlap(b, 0), 0.0), max(-a.overlap(b, 1), 0.0))
        return (clear and gap <= tol.next_to_m + tol.eps,
                f"distanza nel piano = {gap:.3f} m (max {tol.next_to_m}){note}")

    axis, sign = _DIRECTIONS[relation]
    delta = (a.center(0) - b.center(0), a.center(1) - b.center(1))
    ok = delta[axis] * sign > tol.eps and abs(delta[axis]) + tol.eps >= abs(delta[1 - axis])
    wanted = f"d{'xy'[axis]} {'>' if sign > 0 else '<'} 0 e dominante"
    return ok and clear, f"dx = {delta[0]:+.3f}, dy = {delta[1]:+.3f} (serve {wanted}){note}"


# --- aggancio delle label della ground-truth agli oggetti del grafo ---------------------

def _singular(word: str) -> str:
    if len(word) > 3 and word.endswith("es") and word[:-2].endswith(("x", "ch", "sh", "ss")):
        return word[:-2]
    if len(word) > 2 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def words(text: str) -> tuple[str, ...]:
    return tuple(_singular(w) for w in re.findall(r"[a-z]+", text.lower()))


def head_phrase(description: str) -> tuple[str, ...]:
    """Gruppo nominale principale: "lamp with a shade" -> lamp, "stack of books" -> book."""
    parts = _CLAUSE.split(description.lower())[0].split(" of ")
    head = words(parts[0])
    if len(parts) > 1 and head and head[-1] in _COLLECTIVES:
        head = words(parts[1])
    if len(head) > 1 and head[-1] == "set":     # "television set"
        head = head[:-1]
    return head


def match_objects(gt_objects: list[GTObject], graph: SceneGraph) -> dict[str, Optional[SceneObject]]:
    """label -> oggetto del grafo (uno a uno), o None.

    Una keyword deve essere il NOME PRINCIPALE della descrizione o dell'id: cercarla ovunque
    farebbe contare "desk lamp" come scrivania.
    """
    candidates = []
    for gi, gt in enumerate(gt_objects):
        for oi, obj in enumerate(graph.objects):
            sources = ((2, head_phrase(obj.description)), (1, words(obj.id)))
            hits = [(level, len(kw)) for kw in map(words, gt.keywords)
                    for level, source in sources if kw and source[-len(kw):] == kw]
            if hits:        # prima la descrizione, poi la keyword piu' lunga, poi l'ordine
                level, length = max(hits)
                candidates.append((-level, -length, oi, gi))

    matched: dict[str, Optional[SceneObject]] = {gt.label: None for gt in gt_objects}
    used: set[int] = set()
    for *_, oi, gi in sorted(candidates):
        label = gt_objects[gi].label
        if matched[label] is None and oi not in used:
            matched[label] = graph.objects[oi]
            used.add(oi)
    return matched


# --- diagnostica fisica del grafo -------------------------------------------------------

def _boxes(graph: SceneGraph) -> list[tuple[str, Box]]:
    pairs = ((o.id, Box.of(o)) for o in graph.objects)
    return [(i, box) for i, box in pairs if box is not None]


def collisions(graph: SceneGraph, tol: GeoTol = GeoTol()) -> list[str]:
    """Coppie di oggetti che si compenetrano su tutti e tre gli assi."""
    boxes = _boxes(graph)
    return [f"{i} / {j}" for n, (i, a) in enumerate(boxes) for j, b in boxes[n + 1:]
            if min(a.overlap(b, axis) for axis in range(3)) > tol.overlap_m + tol.eps]


def floating(graph: SceneGraph, tol: GeoTol = GeoTol()) -> list[str]:
    """Oggetti sollevati da terra senza nulla sotto che li regga."""
    boxes = _boxes(graph)
    return [i for i, a in boxes
            if a.lo[2] > tol.support_m + tol.eps
            and not any(j != i and _rests_on(a, b, tol) for j, b in boxes)]


# --- valutazione di un turno ------------------------------------------------------------

@dataclass
class MatchedObject:
    id: str
    position: Vec3
    bbox_size: Optional[Vec3]


@dataclass
class RelationResult:
    subject: str
    relation: str
    target: str
    status: Status
    detail: str


@dataclass
class Outcome:
    name: str
    ok: bool
    detail: str = ""


@dataclass
class TurnEval:
    turn: int                                   # da 1
    matched: dict[str, Optional[MatchedObject]]
    relations: list[RelationResult]
    present: list[Outcome]
    absent: list[Outcome]
    state: list[Outcome]
    collisions: list[str]
    floating: list[str]
    extra_objects: list[str]                    # oggetti del grafo senza label (anche doppioni)

    @property
    def relations_ok(self) -> bool:
        return all(r.status == "satisfied" for r in self.relations)

    @property
    def objects_ok(self) -> bool:
        return all(o.ok for o in self.present + self.absent)

    @property
    def full_ok(self) -> bool:
        return self.relations_ok and self.objects_ok and all(o.ok for o in self.state)


def _state_checks(scene: BenchmarkScene, turn: int, graph: Optional[SceneGraph],
                  previous: Optional[SceneGraph], matched: dict[str, Optional[SceneObject]],
                  tol: GeoTol) -> list[Outcome]:
    wanted = scene.turns[turn - 1].expect.state
    checks: list[Outcome] = []
    if wanted.lighting_preset:
        got = graph.lighting_preset if graph else None
        checks.append(Outcome("lighting_preset", got == wanted.lighting_preset,
                              f"atteso {wanted.lighting_preset}, trovato {got}"))
    if wanted.camera_focal_mm is not None:
        got = graph.camera_focal_mm if graph else None
        ok = got is not None and abs(got - wanted.camera_focal_mm) <= tol.focal_mm
        checks.append(Outcome("camera_focal_mm", ok,
                              f"atteso {wanted.camera_focal_mm:g}, trovato {got}"))
    if wanted.camera_height:
        if graph is None or previous is None:
            checks.append(Outcome("camera_height", False, "manca il grafo di confronto"))
        else:
            before, after = previous.camera_position[2], graph.camera_position[2]
            change = after - before if wanted.camera_height == "higher" else before - after
            checks.append(Outcome("camera_height", change > tol.height_m,
                                  f"attesa {wanted.camera_height}: z {before:.2f} -> {after:.2f}"))
    for label, preset in wanted.materials.items():
        got = matched[label].material_preset if matched[label] else None
        checks.append(Outcome(f"material:{label}", got == preset,
                              f"atteso {preset}, trovato {got}"))
    return checks


def evaluate_turn(scene: BenchmarkScene, turn: int, graph: Optional[SceneGraph],
                  previous: Optional[SceneGraph] = None, tol: GeoTol = GeoTol()) -> TurnEval:
    """graph: grafo alla fine del turno (None = turno mai arrivato in fondo -> tutto fallito).
    previous: grafo alla fine del turno precedente (serve per camera piu' bassa/alta)."""
    expect = scene.turns[turn - 1].expect
    matched = match_objects(scene.objects, graph) if graph else {o.label: None for o in scene.objects}

    relations = []
    for r in expect.relations:
        subject, target = matched[r.subject], matched[r.target]
        if subject is None or target is None:
            missing = [n for n, o in ((r.subject, subject), (r.target, target)) if o is None]
            status, detail = "missing_object", f"assente: {', '.join(missing)}"
        else:
            a, b = Box.of(subject), Box.of(target)
            if a is None or b is None:
                status, detail = "not_evaluable", "bbox_size mancante"
            else:
                ok, detail = check_relation(r.relation, a, b, tol)
                status = "satisfied" if ok else "violated"
        relations.append(RelationResult(r.subject, r.relation, r.target, status, detail))

    used = {o.id for o in matched.values() if o}
    return TurnEval(
        turn=turn,
        matched={k: MatchedObject(o.id, o.position, o.bbox_size) if o else None
                 for k, o in matched.items()},
        relations=relations,
        present=[Outcome(n, matched[n] is not None) for n in expect.objects_present],
        # senza grafo non si puo' dire che la rimozione sia riuscita
        absent=[Outcome(n, graph is not None and matched[n] is None) for n in expect.objects_absent],
        state=_state_checks(scene, turn, graph, previous, matched, tol),
        collisions=collisions(graph, tol) if graph else [],
        floating=floating(graph, tol) if graph else [],
        extra_objects=[o.id for o in graph.objects if o.id not in used] if graph else [],
    )
