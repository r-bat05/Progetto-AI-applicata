"""Dati finti deterministici per provare valutatore, runner e pagine senza Blender ne' LLM.

Produce, per le 30 scene e per le due modalita', log RunLog validi con PNG e GLB
semplificati. Gli errori sono iniettati di proposito (vedi FIXED_AT) e i dati sono
marcati mode="mock" in batch.json: NON sono risultati sperimentali.
"""
from __future__ import annotations

import json
import math
import struct
import zlib
from pathlib import Path

from ...contracts import (Action, AssetResult, CameraKeyframe, RunLog, SceneActionPlan, SceneGraph,
                          SceneObject, SpatialRelation, VLMFeedback)
from ..benchmark.schema import BenchmarkScene, Expect, load_dataset
from ..paths import rel_posix, self_ignored_dir

MESH = "mocks/dummy_asset.glb"
GAP = 0.05
SIZES = {  # (x, y, z) in metri
    "desk": (1.4, .7, .75), "chair": (.5, .5, .9), "lamp": (.25, .25, .45), "books": (.3, .22, .15),
    "plant": (.35, .35, .6), "window": (1.2, .1, 1.6), "bookshelf": (.9, .35, 1.8), "sofa": (1.9, .85, .8),
    "table": (1.0, .6, .45), "vase": (.2, .2, .3), "cabinet": (1.2, .45, .7), "bed": (1.6, 2.0, .55),
    "nightstand": (.6, .4, .55), "globe": (.3, .3, .4), "stool": (.4, .4, .45), "wardrobe": (1.2, .6, 2.0),
    "mirror": (.6, .05, 1.2), "laptop": (.35, .25, .22), "bin": (.3, .3, .4), "mug": (.09, .09, .1),
    "candle": (.08, .08, .18), "box": (.25, .2, .15), "clock": (.15, .08, .15), "television": (1.1, .1, .65),
    "speaker": (.25, .25, .5), "dresser": (1.1, .5, .8), "bottle": (.09, .09, .3), "monitor": (.6, .2, .45),
    "keyboard": (.44, .15, .03), "basket": (.4, .4, .35),
}
DESCRIPTIONS = {"books": "stack of books", "bin": "trash bin"}
# scena -> tentativo in cui il ciclo VLM corregge l'errore iniettato (None = mai)
FIXED_AT = {"S04": 1, "S09": 1, "S12": 2, "S15": None, "S17": 1, "S20": 2, "S22": 1, "S26": 1, "S28": None}
FALSE_ALARM = "S07"            # caso "peggiorata": il VLM sbaglia e rovina una scena corretta
FLYTHROUGH = {"S21", "S29"}
AXIS = {"left_of": (0, -1), "right_of": (0, 1), "next_to": (0, 1), "in_front_of": (1, -1), "behind": (1, 1)}


def _seed(*parts) -> int:
    return zlib.crc32("|".join(map(str, parts)).encode())


def oid(label: str) -> str:
    return f"{label}_01"


def layout(labels: list[str], relations: list[tuple[str, str, str]]) -> dict[str, tuple[float, float, float]]:
    """Posizioni (centro della base) che soddisfano le relazioni, target prima del soggetto."""
    pos: dict[str, tuple[float, float, float]] = {}
    pending = list(labels)
    while pending:
        ready = [l for l in pending if all(t in pos for s, _, t in relations if s == l)]
        if not ready:
            raise ValueError(f"relazioni cicliche tra {pending}")
        for label in ready:
            own = sorted((r for r in relations if r[0] == label), key=lambda r: r[1] != "on_top_of")
            p = list(pos[own[0][2]]) if own else [0.0, 0.0, 0.0]
            for _, relation, target in own:
                t, ts, size = pos[target], SIZES[target], SIZES[label]
                if relation == "on_top_of":
                    p = [t[0], t[1], t[2] + ts[2]]
                else:
                    axis, sign = AXIS[relation]
                    p[axis] = t[axis] + sign * ((ts[axis] + size[axis]) / 2 + GAP)
                    p[1 - axis] = t[1 - axis]      # allineato al riferimento, o urta i vicini
            pos[label] = (round(p[0], 4), round(p[1], 4), round(p[2], 4))
            pending.remove(label)
    return pos


def _orbit(position, target, focal) -> list[CameraKeyframe]:
    dx, dy = position[0] - target[0], position[1] - target[1]
    radius, start = math.hypot(dx, dy), math.atan2(dy, dx)
    return [CameraKeyframe(frame=f, focal_mm=focal, target=target, position=(
        round(target[0] + radius * math.cos(start + 2 * math.pi * (f - 1) / 59), 4),
        round(target[1] + radius * math.sin(start + 2 * math.pi * (f - 1) / 59), 4),
        position[2])) for f in range(1, 61)]


def graph_for(scene: BenchmarkScene, expect: Expect, previous: SceneGraph) -> SceneGraph:
    """Il grafo 'corretto' dopo un turno."""
    relations = [(r.subject, r.relation, r.target) for r in expect.relations]
    positions = layout(expect.objects_present, relations)
    old = {o.id: o for o in previous.objects}
    objects = []
    for label in expect.objects_present:
        kept = old.get(oid(label))
        objects.append(SceneObject(
            id=oid(label), description=DESCRIPTIONS.get(label, label), mesh_path=MESH,
            position=positions[label], bbox_size=SIZES[label],
            material_preset=expect.state.materials.get(label, kept.material_preset if kept else None),
            spatial_relations=[SpatialRelation(relation=r, target_id=oid(t))
                               for s, r, t in relations if s == label]))
    x, y, z = previous.camera_position
    z += {"lower": -0.5, "higher": 0.5, None: 0.0}[expect.state.camera_height]
    return SceneGraph(
        scene_id=scene.scene_id, objects=objects, camera_position=(x, y, round(z, 3)),
        camera_target=previous.camera_target,
        camera_focal_mm=expect.state.camera_focal_mm or previous.camera_focal_mm,
        lighting_preset=expect.state.lighting_preset or previous.lighting_preset)


def corrupt(graph: SceneGraph) -> tuple[SceneGraph, str]:
    """Viola geometricamente la prima relazione (le relazioni dichiarate restano invariate)."""
    g = graph.model_copy(deep=True)
    by_id = {o.id: o for o in g.objects}
    subject = next(o for o in g.objects if o.spatial_relations)
    rel = subject.spatial_relations[0]
    target = by_id[rel.target_id]
    x, y, z = subject.position
    tx, ty, tz = target.position
    if rel.relation == "on_top_of":
        subject.position = (round(tx + (target.bbox_size[0] + subject.bbox_size[0]) / 2 + .4, 4), ty, tz)
    elif AXIS[rel.relation][0] == 0:
        subject.position = (round(2 * tx - x, 4), y, z)
    else:
        subject.position = (x, round(2 * ty - y, 4), z)
    return g, f"{subject.id} {rel.relation} {rel.target_id}"


def plan_between(command: str, before: SceneGraph, after: SceneGraph) -> SceneActionPlan:
    old, new = {o.id: o for o in before.objects}, {o.id: o for o in after.objects}
    actions = [Action(op="remove_object", object_id=i) for i in old if i not in new]
    for i, o in new.items():
        if i not in old:
            actions.append(Action(op="add_object", object_id=i, description=o.description,
                                  relations=o.spatial_relations, material_preset=o.material_preset))
            continue
        if o.spatial_relations != old[i].spatial_relations:
            actions.append(Action(op="move_relative", object_id=i, relations=o.spatial_relations))
        if o.material_preset != old[i].material_preset:
            actions.append(Action(op="set_material", object_id=i, material_preset=o.material_preset))
    if after.lighting_preset != before.lighting_preset:
        actions.append(Action(op="set_light", lighting_preset=after.lighting_preset))
    focal = after.camera_focal_mm if after.camera_focal_mm != before.camera_focal_mm else None
    height = round(after.camera_position[2] - before.camera_position[2], 3) or None
    if focal or height:
        actions.append(Action(op="set_camera", camera_focal_mm=focal, camera_height_delta=height))
    return SceneActionPlan(transcript=command, actions=actions)


def _asset(label: str) -> AssetResult:
    source = "triposr" if label in {"globe", "mirror", "candle"} else "mock" if label == "bin" else "polyhaven_clip"
    score = 0.0 if source == "mock" else round(0.18 + _seed("score", label) % 160 / 1000, 3)
    return AssetResult(mesh_path=MESH, source=source, similarity_score=score, metadata={"mock": True})


def _color(label: str) -> tuple[int, int, int]:
    h = _seed("color", label)
    return 60 + h % 160, 60 + (h >> 8) % 160, 60 + (h >> 16) % 160


def write_png(path: Path, graph: SceneGraph, width: int = 320, height: int = 240) -> None:
    """Vista frontale schematica (asse x orizzontale, z verticale)."""
    pixels = bytearray((205, 210, 216) * (width * height))

    def fill(x0, x1, z0, z1, color):
        left, right = (int((v + 3.5) / 7.0 * width) for v in (x0, x1))
        top, bottom = (int(height - (v + 0.5) / 3.0 * height) for v in (z1, z0))
        for row in range(max(top, 0), min(bottom, height)):
            a, b = max(left, 0), min(right, width)
            if b > a:
                pixels[(row * width + a) * 3:(row * width + b) * 3] = bytes(color) * (b - a)

    fill(-3.5, 3.5, -0.5, 0.0, (150, 145, 138))
    for o in sorted(graph.objects, key=lambda o: -o.position[1]):     # prima i piu' lontani
        (x, _, z), (w, _, h) = o.position, o.bbox_size
        fill(x - w / 2, x + w / 2, z, z + h, _color(o.id[:-3]))

    raw = b"".join(b"\x00" + bytes(pixels[r * width * 3:(r + 1) * width * 3]) for r in range(height))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def write_glb(path: Path, graph: SceneGraph) -> None:
    """Un parallelepipedo per oggetto. Blender (x, y, z) -> glTF Y-up (x, z, -y)."""
    corners = [(x, y, z) for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    indices = [i for a, b, c, d in faces for i in (a, b, c, a, c, d)]
    positions = b"".join(struct.pack("<3f", *c) for c in corners)
    index_data = struct.pack(f"<{len(indices)}H", *indices)
    binary = positions + index_data
    binary += b"\x00" * (-len(binary) % 4)

    nodes, meshes, materials = [], [], []
    for i, o in enumerate(graph.objects):
        (x, y, z), (w, d, h) = o.position, o.bbox_size
        r, g, b = (c / 255 for c in _color(o.id[:-3]))
        materials.append({"pbrMetallicRoughness": {"baseColorFactor": [r, g, b, 1], "metallicFactor": 0},
                          "doubleSided": True})
        meshes.append({"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": i}]})
        nodes.append({"name": o.id, "mesh": i, "translation": [x, z + h / 2, -y], "scale": [w, h, d]})
    document = {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes, "meshes": meshes, "materials": materials,
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(positions), "target": 34962},
                        {"buffer": 0, "byteOffset": len(positions), "byteLength": len(index_data), "target": 34963}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 8, "type": "VEC3",
                       "min": [-.5, -.5, -.5], "max": [.5, .5, .5]},
                      {"bufferView": 1, "componentType": 5123, "count": len(indices), "type": "SCALAR"}],
    }
    text = json.dumps(document, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(binary))
                     + struct.pack("<I4s", len(text), b"JSON") + text
                     + struct.pack("<I4s", len(binary), b"BIN\x00") + binary)


def _feedback(failed: str) -> VLMFeedback:
    subject = failed.split()[0]
    return VLMFeedback(is_valid=False, failed_relations=[failed],
                       fix_suggestion=f"Not satisfied: {failed}. Use move_relative on {subject}.")


def _attempts(scene_id: str, turn_is_final: bool, verified: bool,
              correct: SceneGraph) -> list[tuple[SceneGraph, VLMFeedback | None]]:
    """Sequenza (grafo renderizzato, feedback) dei tentativi di un turno."""
    ok = VLMFeedback(is_valid=True)
    broken, failed = corrupt(correct) if correct.objects and any(
        o.spatial_relations for o in correct.objects) else (correct, "")
    if turn_is_final and scene_id == FALSE_ALARM and verified:
        return [(correct, _feedback(failed)), (broken, _feedback(failed))]
    if not (turn_is_final and scene_id in FIXED_AT):
        return [(correct, ok if verified else None)]
    if not verified:
        return [(broken, None)]
    fixed_at = FIXED_AT[scene_id]
    if fixed_at is None:              # feedback identico due volte: il ciclo si ferma
        return [(broken, _feedback(failed))] * 2
    return [(broken, _feedback(failed))] * fixed_at + [(correct, ok)]


def generate(out_dir: Path) -> Path:
    """Scrive <out_dir>/mock/{baseline,verified}/<scene_id>/ e ritorna la cartella del batch."""
    batch = self_ignored_dir(Path(out_dir)) / "mock"
    scenes = load_dataset().scenes
    for mode in ("baseline", "verified"):
        verified = mode == "verified"
        for scene in scenes:
            folder = batch / mode / scene.scene_id
            folder.mkdir(parents=True, exist_ok=True)
            run_id = f"{scene.scene_id}-{'ver' if verified else 'base'}-r1"
            intended = current = SceneGraph(scene_id=scene.scene_id)
            lines = []
            for turn, spec in enumerate(scene.turns, 1):
                final = turn == len(scene.turns)
                correct = graph_for(scene, spec.expect, intended)
                if final and scene.scene_id in FLYTHROUGH:
                    correct.flythrough_keyframes = _orbit(correct.camera_position, correct.camera_target,
                                                          correct.camera_focal_mm)
                sequence = _attempts(scene.scene_id, final, verified, correct)
                for attempt, (graph, feedback) in enumerate(sequence):
                    stem = folder / f"t{turn}_a{attempt}"
                    write_png(stem.with_suffix(".png"), graph)
                    write_glb(stem.with_suffix(".glb"), graph)
                    plan = (plan_between(spec.command, current, graph) if attempt == 0 else
                            SceneActionPlan(transcript=spec.command, actions=[
                                Action(op="move_relative", object_id=o.id, relations=o.spatial_relations)
                                for o in graph.objects if o.spatial_relations][:1]))
                    added = [a.object_id[:-3] for a in plan.actions if a.op == "add_object"]
                    log = RunLog(
                        run_id=run_id, turn=turn, attempt=attempt, user_command=spec.command,
                        verification_enabled=verified, plan=plan, graph_before=current, graph_after=graph,
                        render_path=rel_posix(stem.with_suffix(".png")),
                        glb_path=rel_posix(stem.with_suffix(".glb")),
                        assets=[_asset(label) for label in added], vlm_feedback=feedback,
                        duration_s=round(3 + _seed(run_id, turn, attempt) % 900 / 100, 2))
                    lines.append(log.model_dump_json())
                    current = graph
                intended = correct
            (folder / "log.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (batch / "batch.json").write_text(json.dumps({"batch_id": "mock", "mode": "mock"}), encoding="utf-8")
    return batch
