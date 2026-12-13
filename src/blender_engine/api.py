import math
from pathlib import Path
from ..contracts import (
    CameraKeyframe,
    FlythroughPreset,
    SceneActionPlan,
    SceneGraph,
    SceneObject,
    Vec3,
)
from ..interfaces import AssetResolver
from .engine import render_scene as _render_scene


def _build_flythrough_keyframes(
    cam_pos: Vec3, cam_target: Vec3, focal_mm: float, preset: FlythroughPreset
) -> list[CameraKeyframe]:
    num_frames = 60
    px, py, pz = cam_pos
    tx, ty, tz = cam_target
    dx, dy = px - tx, py - ty
    radius = max(math.hypot(dx, dy), 1.5)
    start_angle = math.atan2(dy, dx)
    keyframes: list[CameraKeyframe] = []

    for frame in range(1, num_frames + 1):
        t = (frame - 1) / (num_frames - 1)
        if preset == "orbit":
            angle = start_angle + t * 2.0 * math.pi
            pos = (tx + radius * math.cos(angle), ty + radius * math.sin(angle), pz)
        elif preset == "dolly_in":
            factor = 1.0 - 0.45 * t
            pos = (tx + dx * factor, ty + dy * factor, pz + (tz - pz) * 0.25 * t)
        elif preset == "pan_left":
            angle = start_angle - math.radians(35.0) * t
            pos = (tx + radius * math.cos(angle), ty + radius * math.sin(angle), pz)
        else:  # pan_right
            angle = start_angle + math.radians(35.0) * t
            pos = (tx + radius * math.cos(angle), ty + radius * math.sin(angle), pz)

        keyframes.append(
            CameraKeyframe(
                frame=frame,
                position=(round(pos[0], 4), round(pos[1], 4), round(pos[2], 4)),
                target=cam_target,
                focal_mm=focal_mm,
            )
        )
    return keyframes


def apply_plan(
    graph: SceneGraph, plan: SceneActionPlan, resolver: AssetResolver
) -> SceneGraph:
    g = graph.model_copy(deep=True)

    for a in plan.actions:
        if a.op == "add_object" and a.object_id and a.description:
            asset = resolver(a.description)
            g.objects = [o for o in g.objects if o.id != a.object_id]
            g.objects.append(
                SceneObject(
                    id=a.object_id,
                    description=a.description,
                    mesh_path=asset.mesh_path,
                    material_preset=a.material_preset,
                    spatial_relations=list(a.relations),
                )
            )

        elif a.op == "remove_object" and a.object_id:
            g.objects = [o for o in g.objects if o.id != a.object_id]
            for obj in g.objects:
                obj.spatial_relations = [
                    r for r in obj.spatial_relations if r.target_id != a.object_id
                ]

        elif a.op == "move_relative" and a.object_id:
            for obj in g.objects:
                if obj.id == a.object_id:
                    obj.spatial_relations = list(a.relations)
                    break

        elif a.op == "transform_object" and a.object_id:
            for obj in g.objects:
                if obj.id == a.object_id:
                    if a.position_delta is not None:
                        px, py, pz = obj.position
                        dx, dy, dz = a.position_delta
                        obj.position = (round(px + dx, 4), round(py + dy, 4), round(pz + dz, 4))
                        # Come da contratto: position_delta mantiene on_top_of e rimuove le altre
                        obj.spatial_relations = [
                            r for r in obj.spatial_relations if r.relation == "on_top_of"
                        ]
                    if a.rotation_delta_deg is not None:
                        rx, ry, rz = obj.rotation_deg
                        drx, dry, drz = a.rotation_delta_deg
                        obj.rotation_deg = (
                            round(rx + drx, 4),
                            round(ry + dry, 4),
                            round(rz + drz, 4),
                        )
                    if a.scale_factor is not None:
                        obj.scale = round(obj.scale * a.scale_factor, 4)
                    break

        elif a.op == "set_material" and a.object_id and a.material_preset:
            for obj in g.objects:
                if obj.id == a.object_id:
                    obj.material_preset = a.material_preset
                    break

        elif a.op == "set_light" and a.lighting_preset:
            g.lighting_preset = a.lighting_preset

        elif a.op == "set_camera":
            if a.camera_focal_mm is not None:
                g.camera_focal_mm = a.camera_focal_mm
            cx, cy, cz = g.camera_position
            tx, ty, tz = g.camera_target
            if a.camera_height_delta is not None:
                cz = max(0.2, cz + a.camera_height_delta)
            if a.camera_distance_factor is not None:
                cx = tx + (cx - tx) * a.camera_distance_factor
                cy = ty + (cy - ty) * a.camera_distance_factor
                cz = max(0.2, tz + (cz - tz) * a.camera_distance_factor)
            if a.camera_orbit_deg is not None:
                rad = math.radians(a.camera_orbit_deg)
                dx, dy = cx - tx, cy - ty
                cx = tx + dx * math.cos(rad) - dy * math.sin(rad)
                cy = ty + dx * math.sin(rad) + dy * math.cos(rad)
            g.camera_position = (round(cx, 4), round(cy, 4), round(cz, 4))

        elif a.op == "animate_camera" and a.flythrough_preset:
            g.flythrough_keyframes = _build_flythrough_keyframes(
                g.camera_position, g.camera_target, g.camera_focal_mm, a.flythrough_preset
            )

    return g


def render_scene(
    graph: SceneGraph,
    output_dir: Path = Path("outputs/latest"),
    tag: str = "step",
) -> tuple[SceneGraph, Path, Path]:
    return _render_scene(graph, output_dir, tag)


# ==============================================================================
# RESOCONTO RIASSUNTIVO — src/blender_engine/api.py
# ==============================================================================
#
# IN BREVE:
# `api.py` è il punto d'ingresso ufficiale (interfaccia pubblica) del Modulo A
# (Blender Engine). Fa da collante tra l'orchestratore (`main.py`), l'agente
# LLM/vocale (Modulo B) e il recuperatore di asset 3D (Modulo C).
#
# COSA FA IN 3 PUNTI:
# 1. Aggiorna lo stato logico della scena (`apply_plan`): prende le azioni
#    richieste dall'utente (aggiungi, rimuovi, sposta, cambia luce o camera) e
#    produce un nuovo `SceneGraph` aggiornato in memoria, senza ancora avviare
#    Blender.
# 2. Recupera gli asset 3D: quando un'azione richiede di aggiungere un oggetto
#    (`add_object`), chiama il `resolver` (Modulo C) per ottenere il file `.glb`.
# 3. Avvia il rendering (`render_scene`): passa il grafo finale a `engine.py`
#    per calcolare le posizioni 3D reali e generare `render.png` e `scene.glb`.
#
# PERCHÉ È STRUTTURATO COSÌ:
# Separare `apply_plan` (veloce, deterministico e in memoria) da `render_scene`
# (pesante, eseguito in sottoprocesso Blender) permette di validare, loggare e
# confrontare lo stato della scena prima e dopo ogni comando vocale senza
# alterare il grafo originale.
#
# ==============================================================================
# SPIEGAZIONE DETTAGLIATA RIGA PER RIGA
# ==============================================================================
#
# ------------------------------------------------------------------------------
# 1. IMPORTAZIONI
# ------------------------------------------------------------------------------
# - `Path` (da `pathlib`): gestisce i percorsi di file e cartelle in modo
#   portabile tra Windows, Linux e macOS.
# - `SceneActionPlan, SceneGraph, SceneObject, SpatialRelation` (da `..contracts`):
#   modelli Pydantic condivisi tra tutti i moduli del progetto:
#     * `SceneGraph`: fotografia completa dello stato della scena 3D (lista
#       oggetti, preset luci, posizione/target/focale della camera).
#     * `SceneObject`: singolo elemento 3D con `id`, `description`, `mesh_path`
#       e relazione spaziale opzionale.
#     * `SpatialRelation`: vincolo dichiarativo tra due oggetti (es. `relation="right_of"`,
#       `target_id="desk_01"`), che verrà poi tradotto in coordinate numeriche
#       dal calcolo delle bounding box in `worker.py`.
#     * `SceneActionPlan`: elenco ordinato di operazioni (`actions`) generate
#       dall'LLM del Modulo B.
# - `AssetResolver` (da `..interfaces`): type hint (Callable) che definisce la
#   firma attesa per la funzione del Modulo C: riceve una descrizione testuale
#   e restituisce un `AssetResult` contenente `.mesh_path`.
# - `render_scene as _render_scene` (da `.engine`): importa il launcher interno
#   da `engine.py` rinominandolo con `_` per evitare collisioni con la funzione
#   pubblica `render_scene` esposta da questo file.
#
# ------------------------------------------------------------------------------
# 2. FUNZIONE `apply_plan(graph, plan, resolver) -> SceneGraph`
# ------------------------------------------------------------------------------
# Parametri:
# - `graph: SceneGraph` -> Stato corrente della scena prima del comando.
# - `plan: SceneActionPlan` -> Piano di azioni deciso dall'LLM (Modulo B).
# - `resolver: AssetResolver` -> Callback del Modulo C per ottenere le mesh `.glb`.
#
# Funzionamento dettagliato:
#
# 1. `g = graph.model_copy(deep=True)`
#    Esegue una copia profonda (deep copy) dell'intero `SceneGraph`. In questo
#    modo la funzione è pura e non modifica `graph` sul posto: l'orchestratore
#    può conservare lo stato precedente per confronti, rollback o logging.
#
# 2. `for a in plan.actions:`
#    Itera sequenzialmente su tutte le azioni atomiche presenti nel piano,
#    gestendo tutte e 5 le operazioni previste da `contracts.py`:
#
#    a) `if a.op == "add_object" and a.object_id:`
#       - `desc = a.description or a.object_id`: usa la descrizione testuale
#         dell'oggetto (o l'ID come fallback) per interrogare il Modulo C.
#       - `asset = resolver(desc)`: recupera o genera il file `.glb` e ne
#         ottiene il percorso tramite `asset.mesh_path`.
#       - `rel = SpatialRelation(...) if a.relation and a.target_id else None`:
#         se l'LLM ha specificato dove collocare l'oggetto rispetto a un altro
#         (es. sopra o accanto a un tavolo), crea il relativo vincolo spaziale.
#       - `g.objects = [o for o in g.objects if o.id != a.object_id]`:
#         garantisce l'idempotenza rimuovendo eventuali oggetti preesistenti con
#         lo stesso `id` prima di inserire il nuovo `SceneObject` aggiornato.
#
#    b) `elif a.op == "remove_object" and a.object_id:`
#       Filtra `g.objects` eliminando l'oggetto il cui `id` corrisponde a
#       `a.object_id`.
#
#    c) `elif a.op == "move_relative" and a.object_id and a.relation and a.target_id:`
#       Cerca l'oggetto già presente nella scena (`obj.id == a.object_id`) e
#       aggiorna la sua `spatial_relation`. Sarà poi `worker.py` in Blender a
#       ricalcolare le nuove coordinate `(x, y, z)` usando le bounding box reali.
#
#    d) `elif a.op == "set_light" and a.lighting_preset:`
#       Aggiorna il preset di illuminazione globale della scena (es. `"morning_sun"`,
#       `"studio"`, `"night"`).
#
#    e) `elif a.op == "set_camera":`
#       - Se `a.camera_focal_mm` è valorizzato, aggiorna la lunghezza focale
#         dell'obiettivo (zoom/grandangolo).
#       - Se `a.camera_height_delta` è valorizzato, modifica l'altezza `cz` della
#         telecamera sommandovi il delta richiesto; `max(0.2, ...)` impedisce
#         alla camera di scendere sotto il livello del pavimento (`z < 0.2 m`).
#
# 3. `return g`
#    Restituisce il nuovo `SceneGraph` pronto per essere passato al rendering.
#
# ------------------------------------------------------------------------------
# 3. FUNZIONE `render_scene(graph, output_dir) -> tuple[SceneGraph, Path, Path]`
# ------------------------------------------------------------------------------
# - Espone la firma pubblica definita in `src/interfaces.py`.
# - Delega interamente l'esecuzione a `_render_scene(graph, output_dir)` in
#   `engine.py`, che serializza il grafo, avvia Blender in modalità headless
#   (`--background`) eseguendo `worker.py` e restituisce la tupla composta da:
#   `(grafo_con_coordinate_e_bbox_reali, percorso_render.png, percorso_scene.glb)`.
# ==============================================================================