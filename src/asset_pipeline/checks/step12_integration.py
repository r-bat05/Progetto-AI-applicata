"""Modulo 3 - Passo 12b: integrazione scrivania + lampada con il Modulo 1 (Blender).

resolve_asset -> apply_plan -> render_scene, poi i controlli I1-I8 del report sul grafo
aggiornato e sul .glb esportato. Non modifica nulla del Modulo 1. Nel branch del Modulo 3
serve la sovrapposizione temporanea di src/blender_engine (report passo 12, par. 3):
senza, il test esce con SKIP.

Codici di uscita: 0 tutto ok, 1 almeno un errore, 2 prerequisito mancante.
Scrive data/asset_pipeline/step12_integration_report.json.

Uso (dalla radice del repository):
    uv run python -m src.asset_pipeline.checks.step12_integration
"""
import json
import logging
import struct
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import trimesh

from src.asset_pipeline import config
from src.asset_pipeline.api import resolve_asset
from src.asset_pipeline.checks.step12_common import (PIVOT_TOLERANCE_M, Report, check_result,
                                              git_commit, load_descriptions, write_report)
from src.contracts import Action, SceneActionPlan, SceneGraph, SpatialRelation

DESK_ID, DESK_TEXT = "desk_01", "wooden desk"
LAMP_ID, LAMP_TEXT = "lamp_01", "vintage brass desk lamp"
OBJECTS = ((DESK_ID, DESK_TEXT), (LAMP_ID, LAMP_TEXT))

TAG = "desk_lamp"
OUTPUT_DIR = config.DATA_DIR / "step12_integration"
REPORT_PATH = config.DATA_DIR / "step12_integration_report.json"
BLENDER_ENGINE_DIR = config.REPO_ROOT / "src" / "blender_engine"

MIN_PNG_BYTES = 10 * 1024
SIZE_TOLERANCE_REL = 0.03      # I3: 3% ...
SIZE_TOLERANCE_ABS_M = 0.005   # ... + 5 mm
ON_TOP_TOLERANCE_M = 0.02      # I5
MAX_GAP_M = 0.05               # I8
OLD_NORMALIZED_SIZE_M = 1.0    # I3d: lato lungo imposto dal vecchio Modulo 1

EXIT_OK, EXIT_ERRORS, EXIT_PREREQUISITE = 0, 1, 2


# --- Prerequisiti (se mancano: SKIP)


def _check_environment(report: Report, payload: dict) -> bool:
    """P1 Modulo A presente, P2 Blender presente, P3 cartella corrente = radice."""
    ready = True
    missing = [name for name in ("engine.py", "worker.py")
               if not (BLENDER_ENGINE_DIR / name).is_file()]
    if missing:
        ready = False
        report.skip("prereq", "P1", f"Modulo A assente (manca {', '.join(missing)}): applica la "
                                    "sovrapposizione di src/blender_engine (report, par. 3)")
        report.skip("prereq", "P2", "Blender non verificabile senza engine.py")
    else:
        report.ok("prereq", "P1", "Modulo A presente (engine.py, worker.py)")
        from src.blender_engine.engine import BLENDER_BIN   # esiste solo con il Modulo A vero

        payload["blender_bin"] = BLENDER_BIN
        if Path(BLENDER_BIN).is_file():
            report.ok("prereq", "P2", f"Blender: {BLENDER_BIN}")
        else:
            ready = False
            report.skip("prereq", "P2", f"Blender non trovato: {BLENDER_BIN} - imposta "
                                        '$env:BLENDER_PATH = "<percorso blender.exe>"')

    # render_scene del Modulo 1 usa la cartella corrente come radice dei mesh_path relativi
    if Path.cwd().resolve() == config.REPO_ROOT:
        report.ok("prereq", "P3", "cartella corrente = radice del repository")
    else:
        ready = False
        report.skip("prereq", "P3", f"lancia il test dalla radice: {config.REPO_ROOT}")
    return ready


def _resolve_assets(report: Report, payload: dict) -> dict | None:
    """P4: i due asset non sono mock e passano check_result.

    Restituisce {id: (AssetResult, misure)}, None se uno dei due non e' utilizzabile.
    """
    try:
        intents = {normalized: intent for _, normalized, intent in load_descriptions()}
    except (OSError, ValueError) as exc:
        intents = {}
        report.warn("prereq", "lista", f"test_descriptions.txt non leggibile, intento 'any': {exc}")

    assets, usable = {}, True
    for object_id, text in OBJECTS:
        result = resolve_asset(text)
        errors, warnings, measures = check_result(result, text, intent=intents.get(text, "any"))
        for message in errors:
            report.skip("prereq", "P4", f"{text}: {message}")
        for message in warnings:
            report.warn("prereq", "P4", f"{text}: {message}")
        if errors:
            usable = False
        else:
            report.ok("prereq", "P4", f"{text}: {result.source} {result.mesh_path}")
        assets[object_id] = (result, measures)
        payload["assets"][object_id] = {"description": text, **measures}
    return assets if usable else None


# --- Scena e render


def _build_inputs() -> tuple[SceneGraph, SceneActionPlan]:
    """Grafo vuoto e piano: scrivania, poi lampada appoggiata sopra."""
    graph = SceneGraph(scene_id="step12_desk_lamp", lighting_preset="morning_sun",
                       camera_position=(2.5, -3.0, 1.6), camera_target=(0.0, 0.0, 0.5),
                       camera_focal_mm=35.0)
    plan = SceneActionPlan(actions=[
        Action(op="add_object", object_id=DESK_ID, description=DESK_TEXT),
        Action(op="add_object", object_id=LAMP_ID, description=LAMP_TEXT,
               relations=[SpatialRelation(relation="on_top_of", target_id=DESK_ID)],
               material_preset=None),
    ])
    return graph, plan


def _check_plan(report: Report, graph: SceneGraph, assets: dict) -> bool:
    """apply_plan ha usato i due asset e ha tenuto la relazione on_top_of.

    False solo se manca un oggetto (in quel caso il render non ha senso).
    """
    objects = {obj.id: obj for obj in graph.objects}
    problems = []
    for object_id, (result, _) in assets.items():
        if object_id not in objects:
            problems.append(f"{object_id} assente dal grafo")
        elif objects[object_id].mesh_path != result.mesh_path:
            problems.append(f"{object_id}: mesh_path {objects[object_id].mesh_path!r} invece di "
                            f"{result.mesh_path!r}")
    lamp = objects.get(LAMP_ID)
    if lamp is not None and not any(rel.relation == "on_top_of" and rel.target_id == DESK_ID
                                    for rel in lamp.spatial_relations):
        problems.append(f"{LAMP_ID} senza la relazione on_top_of {DESK_ID}")

    if problems:
        report.fail("integr", "piano", "; ".join(problems))
    else:
        report.ok("integr", "piano", "apply_plan: mesh_path uguali ai due AssetResult, "
                                     f"{LAMP_ID} on_top_of {DESK_ID}")
    return all(object_id in objects for object_id in assets)


def _check_meshes_exist(report: Report, graph: SceneGraph) -> None:
    """I6 (prima del render): senza il file il worker mette un cubo segnaposto in silenzio."""
    missing = [f"{obj.id}: {obj.mesh_path}" for obj in graph.objects
               if not obj.mesh_path or not (config.REPO_ROOT / obj.mesh_path).is_file()]
    if missing:
        report.fail("integr", "I6", f".glb mancanti prima del render: {', '.join(missing)}")
    else:
        report.ok("integr", "I6", "i due .glb esistono prima del render")


def _render(report: Report, render_scene, graph: SceneGraph, payload: dict) -> tuple | None:
    """(grafo aggiornato, png, glb) oppure None, con il motivo gia' registrato.

    Prima cancella l'output della prova precedente: Blender puo' uscire con codice 0 anche
    se worker.py fallisce, e i file vecchi farebbero passare i controlli.
    """
    try:
        for suffix in (".png", ".glb", "_updated.json", "_input.json"):
            (OUTPUT_DIR / f"{TAG}{suffix}").unlink(missing_ok=True)
    except OSError as exc:
        report.fail("integr", "render", f"output precedente non cancellabile ({exc}): "
                                        "chiudi il file e rilancia")
        return None

    output, problem = None, ""
    start = time.perf_counter()
    try:
        output = render_scene(graph, OUTPUT_DIR, TAG)
    except subprocess.CalledProcessError as exc:
        problem = f"Blender terminato con codice {exc.returncode}: vedi il suo output sopra"
    except FileNotFoundError as exc:
        problem = (f"file mancante ({exc.filename}): worker.py e' fallito, vedi l'output di "
                   "Blender sopra")
    except Exception as exc:  # noqa: BLE001 - errore del Modulo 1: va riportato, non propagato
        problem = f"{type(exc).__name__}: {exc}"
    elapsed = time.perf_counter() - start
    payload["render_time_s"] = round(elapsed, 2)

    if problem:
        report.fail("integr", "render", f"{problem} (dopo {elapsed:.1f} s)")
    else:
        report.ok("integr", "render", f"render_scene completato in {elapsed:.1f} s")
    return output


# --- Lettura del .glb esportato (file Y-up: Blender x, y, z = file x, -z, y)


def _node_bounds(scene: trimesh.Scene, object_id: str) -> np.ndarray | None:
    """[[min], [max]] nel mondo, coordinate del file, della geometria di un oggetto.

    Il nome si cerca anche nei nodi genitori: per le mesh con piu' materiali trimesh crea
    nodi figli con un altro nome ("desk_01" -> "desk_2"). None se non si trova nulla.
    """
    parents = scene.graph.transforms.parents
    boxes = []
    for node, box in scene.bounds_corners.items():
        name, visited = node, set()
        while name is not None and name not in visited:
            if str(name).startswith(object_id):
                boxes.append(box)
                break
            visited.add(name)
            name = parents.get(name)
    if not boxes:
        return None
    corners = np.vstack(boxes)
    return np.array([corners.min(axis=0), corners.max(axis=0)])


def _exported_bounds(report: Report, glb: Path) -> dict:
    """{id: bounds oppure None} letti dal .glb esportato da Blender."""
    try:
        scene = trimesh.load(glb, force="scene")
        return {object_id: _node_bounds(scene, object_id) for object_id, _ in OBJECTS}
    except Exception as exc:  # noqa: BLE001 - file assente o illeggibile
        report.warn("integr", "glb", f"{glb.name} non leggibile: {type(exc).__name__}: {exc}")
        return {object_id: None for object_id, _ in OBJECTS}


def _material_names(glb: Path, object_id: str) -> list[str] | None:
    """Nomi dei materiali dell'oggetto nel JSON del .glb; None se non si possono leggere."""
    try:
        data = glb.read_bytes()
        magic = data[:4]
        length, kind = struct.unpack_from("<I4s", data, 12)   # primo blocco del .glb: JSON
        if magic != b"glTF" or kind != b"JSON":
            return None
        gltf = json.loads(data[20:20 + length])
        names = []
        for node in gltf.get("nodes", []):
            if "mesh" in node and str(node.get("name", "")).startswith(object_id):
                for primitive in gltf["meshes"][node["mesh"]]["primitives"]:
                    names.append(gltf["materials"][primitive["material"]]["name"])
    except (OSError, ValueError, KeyError, IndexError, TypeError, struct.error):
        return None
    return names or None


# --- Controlli I1-I5, I7, I8


def _check_outputs(report: Report, png: Path, glb: Path) -> None:
    """I1: render, scena esportata e grafo aggiornato."""
    updated = png.with_name(f"{TAG}_updated.json")
    problems = [f"manca {path.name}" for path in (png, glb, updated) if not path.is_file()]
    if png.is_file() and png.stat().st_size <= MIN_PNG_BYTES:
        problems.append(f"{png.name} pesa {png.stat().st_size} byte (atteso > {MIN_PNG_BYTES})")
    if problems:
        report.fail("integr", "I1", "; ".join(problems))
    else:
        report.ok("integr", "I1", f"{png.name} ({png.stat().st_size // 1024} KB), {glb.name}, "
                                  f"{updated.name}")


def _within(actual: float, expected: float) -> bool:
    return abs(actual - expected) <= SIZE_TOLERANCE_REL * abs(expected) + SIZE_TOLERANCE_ABS_M


def _fmt(values) -> str:
    return "x".join(f"{value:.3f}" for value in values)


def _check_sizes(report: Report, objects: dict, assets: dict, exported: dict,
                 payload: dict) -> None:
    """I2 bbox_size presente, I3 misure reali conservate, I3d diagnosi del riscalamento a 1 m."""
    compared = {}
    for object_id, (_, measures) in assets.items():
        obj = objects.get(object_id)
        if obj is None or obj.bbox_size is None:
            report.fail("integr", "I2", f"{object_id}: bbox_size mancante")
            report.skip("integr", "I3", f"{object_id}: non confrontabile senza bbox_size")
            continue
        report.ok("integr", "I2", f"{object_id}: bbox_size {_fmt(obj.bbox_size)}")
        ex, ey, ez = measures["extents_m"]   # file Y-up: Blender Z = file Y, Blender Y = file Z
        expected = (ex * obj.scale, ez * obj.scale, ey * obj.scale)
        compared[object_id] = (obj.bbox_size, expected)
        payload["measurements"][object_id] = {
            "bbox_size": list(obj.bbox_size), "expected": [round(v, 4) for v in expected],
            "position": list(obj.position)}

    rescaled = len(compared) == len(assets) and all(
        _within(max(actual), OLD_NORMALIZED_SIZE_M)
        and not _within(max(expected), OLD_NORMALIZED_SIZE_M)
        for actual, expected in compared.values())

    for object_id, (actual, expected) in compared.items():
        detail = f"{object_id}: Blender {_fmt(actual)} m, attese {_fmt(expected)} m"
        if all(_within(a, e) for a, e in zip(actual, expected)):
            report.ok("integr", "I3", detail)
            continue
        box = exported.get(object_id)
        if box is not None:   # aiuta a capire se e' sbagliata la geometria o solo bbox_size
            dx, dy, dz = box[1] - box[0]
            detail += f", geometria esportata {_fmt((dx, dz, dy))} m"
        if rescaled:
            detail += " - I3d: il Modulo 1 riscala a 1 m, correzione non applicata"
        report.fail("integr", "I3", detail)


def _check_heights(report: Report, objects: dict) -> None:
    """I4: la lampada e' piu' bassa della scrivania."""
    desk, lamp = objects.get(DESK_ID), objects.get(LAMP_ID)
    if desk is None or lamp is None or desk.bbox_size is None or lamp.bbox_size is None:
        report.skip("integr", "I4", "non verificabile senza le due bbox_size")
        return
    detail = f"lampada {lamp.bbox_size[2]:.3f} m, scrivania {desk.bbox_size[2]:.3f} m"
    if lamp.bbox_size[2] < desk.bbox_size[2]:
        report.ok("integr", "I4", detail)
    else:
        report.warn("integr", "I4", f"la lampada non e' piu' bassa: {detail}")


def _check_placement(report: Report, exported: dict) -> None:
    """I5 lampada sopra la scrivania, I8 distanza tra base e sommita' (geometria esportata)."""
    desk, lamp = exported.get(DESK_ID), exported.get(LAMP_ID)
    if desk is None or lamp is None:
        missing = [object_id for object_id, _ in OBJECTS if exported.get(object_id) is None]
        report.warn("integr", "I5", f"NON VERIFICABILE: nodi non trovati ({', '.join(missing)})")
        report.skip("integr", "I8", "NON VERIFICABILE: stesso motivo di I5")
        return

    gap = float(lamp[0][1] - desk[1][1])                     # Y del file = altezza
    centre_x = float(lamp[0][0] + lamp[1][0]) / 2
    centre_z = float(lamp[0][2] + lamp[1][2]) / 2
    inside = bool(desk[0][0] <= centre_x <= desk[1][0] and desk[0][2] <= centre_z <= desk[1][2])
    detail = (f"base lampada - sommita' scrivania = {gap * 100:+.1f} cm, centro della lampada "
              f"{'dentro' if inside else 'FUORI da'} l'impronta")
    if abs(gap) <= ON_TOP_TOLERANCE_M and inside:
        report.ok("integr", "I5", detail)
    else:
        report.fail("integr", "I5", detail)

    # sotto lo zero si tollera solo il rumore numerico (1 mm)
    if -PIVOT_TOLERANCE_M <= gap <= MAX_GAP_M:
        report.ok("integr", "I8", f"base a {gap * 100:+.1f} cm dalla sommita' della scrivania")
    else:
        problem = "compenetrazione" if gap < 0 else "lampada sospesa"
        report.warn("integr", "I8", f"{problem}: {gap * 100:+.1f} cm (atteso 0-5 cm)")


def _check_lamp_colors(report: Report, glb: Path) -> None:
    """I7: il materiale base del worker non ha coperto i colori per vertice della lampada."""
    names = _material_names(glb, LAMP_ID)
    if names is None:
        report.warn("integr", "I7", "NON VERIFICABILE: materiale della lampada non leggibile")
    elif any(name.split(".")[0] == f"Mat_{LAMP_ID}" for name in names):
        report.warn("integr", "I7", "colori per vertice sovrascritti (punto 2 di cose_da_sistemare)")
    else:
        report.ok("integr", "I7", f"materiale lampada: {', '.join(names)}")


# --- Orchestrazione


def _run(report: Report, payload: dict) -> bool:
    """Esegue il test. False se manca un prerequisito."""
    if not _check_environment(report, payload):
        return False
    assets = _resolve_assets(report, payload)
    if assets is None:
        return False

    from src.blender_engine.api import apply_plan, render_scene   # solo dopo P1

    graph, plan = _build_inputs()
    new_graph = apply_plan(graph, plan, resolve_asset)
    if not _check_plan(report, new_graph, assets):
        return True
    _check_meshes_exist(report, new_graph)

    output = _render(report, render_scene, new_graph, payload)
    if output is None:
        report.skip("integr", "I1-I5", "non eseguiti: render fallito")
        report.skip("integr", "I7-I8", "non eseguiti: render fallito")
        return True

    updated_graph, png, glb = output
    payload["graph"] = updated_graph.model_dump(mode="json")
    payload["png"] = str(png)
    objects = {obj.id: obj for obj in updated_graph.objects}
    exported = _exported_bounds(report, glb)

    _check_outputs(report, png, glb)
    _check_sizes(report, objects, assets, exported, payload)
    _check_heights(report, objects)
    _check_placement(report, exported)
    _check_lamp_colors(report, glb)
    return True


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    report = Report()
    payload: dict = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                     "git_commit": git_commit(), "blender_bin": None, "assets": {},
                     "measurements": {}, "render_time_s": None, "png": None, "graph": None}
    print(f"Passo 12b - commit {payload['git_commit']}")

    # niente traceback di api nel terminale: il motivo di un mock e' gia' negli esiti
    api_log = logging.getLogger("src.asset_pipeline.api")

    def no_traceback(record: logging.LogRecord) -> bool:
        return record.exc_info is None

    api_log.addFilter(no_traceback)
    try:
        ready = _run(report, payload)
    except Exception as exc:  # noqa: BLE001 - es. errore in apply_plan del Modulo 1
        ready = True
        report.fail("integr", "eccezione", f"{type(exc).__name__}: {exc}")
    finally:
        api_log.removeFilter(no_traceback)

    if not ready:
        exit_code = EXIT_PREREQUISITE
        print("SKIP: prerequisito mancante, integrazione non eseguita")
    else:
        exit_code = EXIT_ERRORS if report.n_errors else EXIT_OK

    payload.update(checks=report.entries, summary=report.summary(), exit_code=exit_code)
    try:
        write_report(payload, REPORT_PATH)
        print(f"Report JSON: {REPORT_PATH}")
    except OSError as exc:
        print(f"Report JSON non scritto: {exc}")
    if payload["png"] and Path(payload["png"]).is_file():
        print(f"Controlla a occhio il render: {payload['png']}")
    print(f"Integrazione: {report.n_ok} ok, {report.n_errors} errori, "
          f"{report.n_warnings} avvisi")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
