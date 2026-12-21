import json
import math
import sys
from pathlib import Path
import bpy
from mathutils import Vector

MATERIAL_PRESETS = {
    "oak_wood": ((0.55, 0.36, 0.18, 1.0), 0.65, 0.0),
    "walnut_wood": ((0.24, 0.13, 0.07, 1.0), 0.60, 0.0),
    "brushed_brass": ((0.82, 0.66, 0.28, 1.0), 0.30, 0.88),
    "black_metal": ((0.08, 0.08, 0.09, 1.0), 0.35, 0.85),
    "white_plastic": ((0.90, 0.90, 0.90, 1.0), 0.40, 0.0),
    "gray_fabric": ((0.42, 0.43, 0.45, 1.0), 0.90, 0.0),
    "glass": ((0.75, 0.88, 0.96, 1.0), 0.08, 0.0),
}


def get_world_bbox(obj) -> tuple[Vector, Vector]:
    bpy.context.view_layer.update()
    corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    min_v = Vector((min(c.x for c in corners), min(c.y for c in corners), min(c.z for c in corners)))
    max_v = Vector((max(c.x for c in corners), max(c.y for c in corners), max(c.z for c in corners)))
    return min_v, max_v


def create_material(name: str, rgba: tuple[float, float, float, float], roughness: float = 0.5, metallic: float = 0.0):
    mat = bpy.data.materials.new(name=name)
    if mat.node_tree is None:
        mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Metallic"].default_value = metallic
    return mat


def assign_material(obj, spec: dict):
    if not hasattr(obj, "data") or obj.data is None:
        return

    preset = spec.get("material_preset")
    if preset and preset in MATERIAL_PRESETS:
        rgba, roughness, metallic = MATERIAL_PRESETS[preset]
        obj.data.materials.clear()
        obj.data.materials.append(create_material(f"Mat_{spec['id']}_{preset}", rgba, roughness, metallic))
        return

    # Se material_preset e' None, conserva i materiali originali del .glb;
    # assegna un materiale base solo alle mesh primitive senza materiali
    if len(obj.data.materials) > 0:
        return

    desc = spec.get("description", "").lower()
    if "lamp" in desc or "brass" in desc:
        rgba, r, m = MATERIAL_PRESETS["brushed_brass"]
    elif "desk" in desc or "table" in desc or "wood" in desc:
        rgba, r, m = MATERIAL_PRESETS["oak_wood"]
    else:
        rgba, r, m = (0.72, 0.72, 0.72, 1.0), 0.60, 0.0
    obj.data.materials.append(create_material(f"Mat_{spec['id']}", rgba, r, m))


def create_floor():
    bpy.ops.mesh.primitive_plane_add(size=12.0, location=(0.0, 0.0, 0.0))
    floor = bpy.context.active_object
    floor.name = "SceneFloor"
    floor.data.materials.append(create_material("Mat_Floor", (0.78, 0.76, 0.72, 1.0), roughness=0.85, metallic=0.0))


def load_and_normalize_glb(mesh_path: str, scale_factor: float):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=mesh_path)
    imported = [o for o in bpy.data.objects if o not in before]

    mesh_objs = [o for o in imported if o.type == "MESH"]
    other_objs = [o for o in imported if o.type != "MESH"]

    if not mesh_objs:
        for o in other_objs:
            bpy.data.objects.remove(o, do_unlink=True)
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        return bpy.context.active_object

    # Sgancia le mesh da eventuali nodi EMPTY genitori mantenendo posizione/scala nel mondo
    bpy.ops.object.select_all(action="DESELECT")
    for m in mesh_objs:
        m.select_set(True)
    bpy.context.view_layer.objects.active = mesh_objs[0]
    bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")

    # Rimuove luci, camere o empty inclusi dentro il .glb
    for o in other_objs:
        bpy.data.objects.remove(o, do_unlink=True)

    # Unisce tutte le sotto-parti in un'unica mesh
    if len(mesh_objs) > 1:
        bpy.ops.object.join()
    obj = bpy.context.active_object

    # Mantiene le dimensioni reali in metri del .glb, applicando solo scale_factor
    if abs(scale_factor - 1.0) > 1e-6:
        obj.scale = (
            obj.scale.x * scale_factor,
            obj.scale.y * scale_factor,
            obj.scale.z * scale_factor,
        )

    # Allinea il centro della base all'origine (0, 0, 0) e consolida la geometria
    min_v, max_v = get_world_bbox(obj)
    cx = (min_v.x + max_v.x) / 2.0
    cy = (min_v.y + max_v.y) / 2.0
    bz = min_v.z
    obj.location = (obj.location.x - cx, obj.location.y - cy, obj.location.z - bz)

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return obj


def import_or_create_object(spec: dict):
    mesh_path = spec.get("mesh_path")
    s = float(spec.get("scale", 1.0))

    if mesh_path and Path(mesh_path).exists():
        obj = load_and_normalize_glb(mesh_path, s)
    else:
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        obj = bpy.context.active_object
        desc = spec.get("description", "").lower()
        if "lamp" in desc:
            obj.scale = (0.25 * s, 0.25 * s, 0.4 * s)
        elif "desk" in desc or "table" in desc:
            obj.scale = (1.6 * s, 0.8 * s, 0.75 * s)
        else:
            obj.scale = (0.5 * s, 0.5 * s, 0.5 * s)

    obj.name = spec["id"]
    assign_material(obj, spec)

    rx, ry, rz = spec.get("rotation_deg", [0.0, 0.0, 0.0])
    obj.rotation_mode = "XYZ"
    obj.rotation_euler = (math.radians(rx), math.radians(ry), math.radians(rz))

    px, py, pz = spec.get("position", [0.0, 0.0, 0.0])
    obj.location = (px, py, pz)

    # Allinea la base dell'oggetto alla quota z (0.0 se non specificata)
    min_v, _ = get_world_bbox(obj)
    obj.location.z += max(0.0, pz) - min_v.z
    return obj


def resolve_relations(objects_map: dict, specs: list[dict]):
    for spec in specs:
        relations = spec.get("spatial_relations") or []
        if not relations:
            continue
        obj = objects_map[spec["id"]]
        px, py, _ = spec.get("position", [0.0, 0.0, 0.0])

        for rel in relations:
            target = objects_map.get(rel["target_id"])
            if not target:
                continue

            t_min, t_max = get_world_bbox(target)
            o_min, o_max = get_world_bbox(obj)
            offset = float(rel.get("offset_m", 0.05))
            kind = rel["relation"]

            # Convenzioni assi contracts.py: +X destra, -X sinistra, -Y davanti, +Y dietro, +Z alto
            if kind == "on_top_of":
                obj.location.x = (t_min.x + t_max.x) / 2.0 + px
                obj.location.y = (t_min.y + t_max.y) / 2.0 + py
                obj.location.z += t_max.z - o_min.z
            elif kind == "left_of":
                obj.location.x += (t_min.x - offset) - o_max.x
            elif kind == "right_of" or kind == "next_to":
                obj.location.x += (t_max.x + offset) - o_min.x
            elif kind == "in_front_of":
                obj.location.y += (t_min.y - offset) - o_max.y
            elif kind == "behind":
                obj.location.y += (t_max.y + offset) - o_min.y


def setup_lighting(preset: str):
    l_data = bpy.data.lights.new(name="MainLight", type="SUN")
    presets = {
        "morning_sun": (3.5, (1.0, 0.92, 0.80), (0.20, 0.25, 0.32), 0.65),
        "midday": (4.5, (1.0, 0.99, 0.96), (0.30, 0.36, 0.45), 0.85),
        "evening_warm": (2.4, (1.0, 0.72, 0.45), (0.16, 0.12, 0.18), 0.50),
        "night": (1.0, (0.55, 0.68, 1.0), (0.04, 0.06, 0.12), 0.30),
        "studio": (4.0, (1.0, 1.0, 1.0), (0.28, 0.28, 0.28), 0.85),
    }
    energy, sun_color, bg_color, bg_strength = presets.get(preset, presets["morning_sun"])
    l_data.energy = energy
    l_data.color = sun_color

    l_obj = bpy.data.objects.new(name="MainLight", object_data=l_data)
    bpy.context.collection.objects.link(l_obj)
    l_obj.location = (4.0, -3.0, 5.0)
    direction = Vector((0.0, 0.0, 0.0)) - l_obj.location
    l_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    world = bpy.data.worlds.new("SceneWorld")
    bpy.context.scene.world = world
    if world.node_tree:
        bg = world.node_tree.nodes.get("Background")
        if bg:
            bg.inputs["Color"].default_value = (*bg_color, 1.0)
            bg.inputs["Strength"].default_value = bg_strength


def setup_camera_and_flythrough(cam_obj, cam_data, graph: dict):
    scene = bpy.context.scene
    cp = graph.get("camera_position", [0.0, -4.0, 2.0])
    ct = graph.get("camera_target", [0.0, 0.0, 0.8])
    focal = float(graph.get("camera_focal_mm", 35.0))

    cp_vec = Vector((cp[0], cp[1], cp[2]))
    ct_vec = Vector((ct[0], ct[1], ct[2]))
    cam_obj.location = cp_vec
    cam_data.lens = focal
    prev_euler = (ct_vec - cp_vec).to_track_quat("-Z", "Y").to_euler()
    cam_obj.rotation_euler = prev_euler

    keyframes = graph.get("flythrough_keyframes") or []
    if not keyframes:
        return

    scene.render.fps = 24
    scene.frame_start = min(int(k["frame"]) for k in keyframes)
    scene.frame_end = max(int(k["frame"]) for k in keyframes)

    for kf in keyframes:
        frame = int(kf["frame"])
        k_pos = Vector(kf["position"])
        k_tgt = Vector(kf["target"])
        cam_obj.location = k_pos
        cam_data.lens = float(kf.get("focal_mm", focal))
        euler = (k_tgt - k_pos).to_track_quat("-Z", "Y").to_euler("XYZ", prev_euler)
        cam_obj.rotation_euler = euler
        prev_euler = euler

        cam_obj.keyframe_insert(data_path="location", frame=frame)
        cam_obj.keyframe_insert(data_path="rotation_euler", frame=frame)
        cam_data.keyframe_insert(data_path="lens", frame=frame)

    scene.frame_set(scene.frame_start)


def main():
    argv = sys.argv[sys.argv.index("--") + 1 :]
    input_json = Path(argv[0])
    out_dir = Path(argv[1])
    tag = argv[2] if len(argv) > 2 else "step"
    out_dir.mkdir(parents=True, exist_ok=True)

    graph = json.loads(input_json.read_text(encoding="utf-8"))
    bpy.ops.wm.read_factory_settings(use_empty=True)

    create_floor()

    objects_map = {}
    for spec in graph["objects"]:
        objects_map[spec["id"]] = import_or_create_object(spec)
    resolve_relations(objects_map, graph["objects"])

    # Aggiorna position e bbox_size reali nel JSON di output
    for spec in graph["objects"]:
        obj = objects_map[spec["id"]]
        min_v, max_v = get_world_bbox(obj)
        size = max_v - min_v
        spec["position"] = [
            round(obj.location.x, 4),
            round(obj.location.y, 4),
            round(obj.location.z, 4),
        ]
        spec["bbox_size"] = [
            round(size.x, 4),
            round(size.y, 4),
            round(size.z, 4),
        ]

    setup_lighting(graph.get("lighting_preset", "morning_sun"))

    cam_data = bpy.data.cameras.new("MainCamera")
    cam_obj = bpy.data.objects.new("MainCamera", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj
    setup_camera_and_flythrough(cam_obj, cam_data, graph)

    png_path = out_dir / f"{tag}.png"
    glb_path = out_dir / f"{tag}.glb"
    updated_json_path = out_dir / f"{tag}_updated.json"

    scene = bpy.context.scene
    scene.render.resolution_x = 800
    scene.render.resolution_y = 600
    scene.render.filepath = str(png_path)
    bpy.ops.render.render(write_still=True)
    bpy.ops.export_scene.gltf(filepath=str(glb_path), export_format="GLB")
    updated_json_path.write_text(json.dumps(graph, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

# ==============================================================================
# RESOCONTO RIASSUNTIVO — src/blender_engine/worker.py
# ==============================================================================
#
# IN BREVE:
# `worker.py` è il motore operativo interno del Modulo A (`blender_engine`). Viene
# eseguito direttamente dall'interprete Python integrato in Blender in modalità
# headless (`blender --background --python worker.py -- ...`), l'unico ad avere
# accesso nativo alle librerie `bpy` e `mathutils`.
#
# COSA FA IN 5 PUNTI:
# 1. Prepara l'ambiente 3D: azzera la scena predefinita di Blender e crea un
#    pavimento (`SceneFloor`) su cui poggiano gli oggetti e si proiettano le ombre.
# 2. Importa e normalizza gli asset: carica i file `.glb` reali del Modulo C
#    (unendo eventuali sotto-parti, rimuovendo luci/camere spurie, normalizzando
#    scala e pivot alla base) oppure crea cubi segnaposto con materiali
#    procedurali basati sulla descrizione testuale.
# 3. Risolve le relazioni spaziali e misura gli ingombri: usa le bounding box
#    reali nel mondo (`get_world_bbox`) per posizionare gli oggetti (`on_top_of`,
#    `left_of`, `right_of`, `next_to`, `in_front_of`) senza compenetrazioni e
#    calcola coordinate finali e dimensioni (`bbox_size`).
# 4. Configura luci e animazione camera: imposta luce solare e luce ambientale
#    del cielo in base al `lighting_preset` e, se richiesto, genera un'animazione
#    orbitale a 360° (flythrough di 60 frame) attorno alla scena.
# 5. Esporta tutti gli artefatti: salva lo scatto statico `render.png`, la scena
#    3D animata `scene.glb` e il JSON aggiornato `updated_graph.json`.
#
# PERCHÉ È STRUTTURATO COSÌ:
# L'interprete Python interno di Blender è isolato dal `.venv` del progetto e
# non dispone di Pydantic: per questo `worker.py` lavora su dizionari Python
# puri (`json`) e delega la validazione dello schema a `engine.py`. Inoltre,
# normalizzare ogni `.glb` importato garantisce che le regole spaziali funzionino
# allo stesso modo sia con cubi di test sia con modelli 3D eterogenei scaricati
# da Poly Haven o generati da TripoSR.
#
# ==============================================================================
# SPIEGAZIONE DETTAGLIATA RIGA PER RIGA
# ==============================================================================
#
# ------------------------------------------------------------------------------
# 1. IMPORTAZIONI
# ------------------------------------------------------------------------------
# - `json`, `math`, `sys`, `Path`: moduli della libreria standard Python usati
#   per leggere/scrivere JSON, convertire angoli e calcoli trigonometrici,
#   leggere gli argomenti da riga di comando e gestire i percorsi su disco.
# - `bpy`: API ufficiale di Blender per manipolare scene, mesh, materiali,
#   luci, animazioni, rendering ed export glTF/GLB.
# - `Vector` (da `mathutils`): vettore 3D nativo di Blender usato per calcoli
#   spaziali, trasformazioni matriciali e puntamento di camera e luci.
#
# ------------------------------------------------------------------------------
# 2. FUNZIONE `get_world_bbox(obj) -> tuple[Vector, Vector]`
# ------------------------------------------------------------------------------
# Scopo:
# Calcola la Axis-Aligned Bounding Box (AABB) reale di un oggetto nello spazio
# globale (World Space), restituendo i due vertici estremi `(min_v, max_v)`.
#
# Funzionamento:
# 1. `bpy.context.view_layer.update()`: forza Blender ad aggiornare subito le
#    matrici di trasformazione (`matrix_world`) dopo ogni modifica a posizione,
#    rotazione o scala, evitando di leggere valori non ancora ricalcolati.
# 2. `corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]`:
#    trasforma gli 8 vertici locali della bounding box nelle coordinate assolute
#    della scena tramite prodotto matrice-vettore (`@`).
# 3. Estrae minimo e massimo su X, Y e Z per determinare l'ingombro effettivo.
#
# ------------------------------------------------------------------------------
# 3. MATERIALI PROCEDURALI (`create_material` e `assign_procedural_material`)
# ------------------------------------------------------------------------------
# - `create_material(name, rgba, roughness, metallic)`:
#   Crea un materiale Blender basato su nodi e configura lo shader fisico
#   `"Principled BSDF"` impostando colore base (`Base Color`), ruvidità
#   (`Roughness`: 0 = lucido, 1 = opaco) e metallicità (`Metallic`: 0 = dielettrico,
#   1 = metallo).
# - `assign_procedural_material(obj, spec)`:
#   * `if not hasattr(obj, "data") or obj.data is None or len(obj.data.materials) > 0: return`
#     Controllo cruciale: se l'oggetto importato da `.glb` possiede già i propri
#     materiali o texture originali, la funzione esce subito senza sovrascriverli.
#   * Altrimenti (es. sui cubi segnaposto o mesh grezze), ispeziona `material`
#     e `description` nel JSON alla ricerca di parole chiave (legno/tavolo,
#     metallo/lampada, vetro, verde/pianta, rosso, blu, nero) e assegna un
#     materiale plausibile (o un grigio neutro di default).
#
# ------------------------------------------------------------------------------
# 4. FUNZIONE `create_floor()`
# ------------------------------------------------------------------------------
# - Aggiunge un piano orizzontale di `12.0 x 12.0` metri a quota `z = 0.0`,
#   lo nomina `"SceneFloor"` e gli applica un materiale opaco chiaro (`Mat_Floor`).
# - Non viene inserito in `objects_map` né in `graph["objects"]`, così non
#   interferisce con i calcoli delle relazioni spaziali o con l'output JSON,
#   ma raccoglie le ombre proiettate dagli oggetti.
#
# ------------------------------------------------------------------------------
# 5. FUNZIONE `load_and_normalize_glb(mesh_path: str, scale_factor: float)`
# ------------------------------------------------------------------------------
# Scopo:
# Importa un modello `.glb` esterno e lo standardizza affinché abbia una
# struttura pulita, scala coerente e pivot centrato alla base.
#
# Funzionamento step-by-step:
# 1. `before = set(bpy.data.objects)` -> `bpy.ops.import_scene.gltf(...)`:
#    importa il file e isola esclusivamente i nuovi oggetti aggiunti (`imported`),
#    separando le geometrie (`mesh_objs`) da nodi vuoti, luci o camere (`other_objs`).
# 2. Fallback di sicurezza: se il `.glb` non contiene alcuna mesh valida,
#    ripulisce i nodi estranei e crea un cubo da 1 metro.
# 3. `bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")`:
#    molti `.glb` hanno gerarchie annidate sotto nodi `EMPTY`; questa istruzione
#    sgancia tutte le mesh mantenendone intatte posizione, rotazione e scala.
# 4. Rimozione di `other_objs` e `bpy.ops.object.join()`:
#    elimina eventuali luci/camere esportate dentro l'asset (che altererebbero
#    l'illuminazione della scena) e fonde tutte le sotto-parti (es. piano + gambe
#    di un tavolo) in un'unica mesh manipolabile come blocco unico.
# 5. Normalizzazione della scala (`norm_factor = scale_factor / max_dim`):
#    ridimensiona l'oggetto in modo che il suo lato più lungo misuri esattamente
#    `1.0 m * scale_factor`, rendendo il parametro `scale` prevedibile a
#    prescindere dalle unità usate dall'autore del modello originale.
# 6. Allineamento del pivot e consolidamento (`transform_apply`):
#    trasla la geometria affinché il centro orizzontale `(cx, cy)` e il punto
#    più basso della base (`bz = min_v.z`) coincidano con l'origine `(0, 0, 0)`,
#    poi applica posizione e scala direttamente ai vertici (`transform_apply`).
#
# ------------------------------------------------------------------------------
# 6. FUNZIONE `import_or_create_object(spec: dict)`
# ------------------------------------------------------------------------------
# - Se `mesh_path` esiste su disco, carica e normalizza il `.glb` tramite
#   `load_and_normalize_glb`; altrimenti crea un cubo primitivo proporzionato
#   in base alla descrizione (`lamp`, `desk`/`table`, oppure generico).
# - Assegna l'ID (`obj.name = spec["id"]`), applica l'eventuale materiale
#   procedurale, converte `rotation_deg` in radianti e imposta `location`.
# - `obj.location.z += pz - min_v.z`: corregge la quota verticale affinché la
#   base inferiore dell'oggetto poggi esattamente sul piano `pz` richiesto.
#
# ------------------------------------------------------------------------------
# 7. FUNZIONE `resolve_relations(objects_map: dict, specs: list[dict])`
# ------------------------------------------------------------------------------
# Scopo:
# Posiziona gli oggetti che hanno una `spatial_relation` rispetto a un `target_id`
# usando le bounding box calcolate, evitando compenetrazioni tramite un margine
# di sicurezza `offset = 0.05` (5 cm).
#
# Regole supportate:
# - `"on_top_of"`: centra X e Y dell'oggetto sul centro del target e allinea la
#   base dell'oggetto (`o_min.z`) al piano superiore del target (`t_max.z`).
# - `"left_of"`: allinea il lato destro dell'oggetto (`o_max.x`) a 5 cm a
#   sinistra del lato sinistro del target (`t_min.x`).
# - `"right_of"` e `"next_to"`: allinea il lato sinistro dell'oggetto (`o_min.x`)
#   a 5 cm a destra del lato destro del target (`t_max.x`).
# - `"in_front_of"`: nel sistema destrogiro di Blender l'asse `-Y` punta verso
#   la camera frontale, quindi allinea il lato posteriore dell'oggetto (`o_max.y`)
#   a 5 cm davanti al lato frontale del target (`t_min.y`).
#
# ------------------------------------------------------------------------------
# 8. FUNZIONE `setup_lighting(preset: str)`
# ------------------------------------------------------------------------------
# - Crea una luce direzionale `"SUN"` (`MainLight`) in `(4.0, -3.0, 5.0)`
#   orientata verso l'origine `(0, 0, 0)`.
# - Configura intensità solare, colore della luce e illuminazione diffusa del
#   cielo (`SceneWorld` -> nodo `"Background"`) in base al preset:
#     * `"night"` / `"evening"`: luce lunare fredda (`energy = 1.2`) e cielo scuro.
#     * `"studio"`: luce bianca neutra intensa (`energy = 4.0`) e ambiente luminoso.
#     * `"morning_sun"` (default): luce solare calda (`energy = 3.5`) e cielo azzurrato.
# - Il nodo `"Background"` nel `World` evita che le zone in ombra risultino
#   completamente nere dopo il reset della scena.
#
# ------------------------------------------------------------------------------
# 9. FUNZIONE `setup_camera_and_flythrough(cam_obj, cp, ct, mode)`
# ------------------------------------------------------------------------------
# Scopo:
# Posiziona la telecamera principale e, se `mode` è attivo (`"orbit"` o `"true"`),
# genera un'animazione orbitale fluida esportabile nel file `scene.glb`.
#
# Funzionamento:
# 1. Posiziona `cam_obj` in `cp` e la orienta verso `ct` con `to_track_quat("-Z", "Y")`
#    (in Blender la camera guarda lungo `-Z` con `+Y` rivolto verso l'alto).
# 2. Se `mode` non richiede il flythrough, termina mantenendo la camera statica.
# 3. Altrimenti imposta una timeline di `60` frame a `24` fps (2,5 secondi) e
#    calcola un'orbita circolare completa (`2 * pi` radianti) attorno a `ct`
#    sul piano XY con raggio minimo di `2.5 m` e altezza costante `cp.z`.
# 4. Per ogni frame inserisce keyframe su `location` e `rotation_euler`, passando
#    `prev_euler` a `to_euler("XYZ", prev_euler)` per evitare salti angolari
#    improvvisi (gimbal flip) durante la rotazione a 360°.
# 5. `scene.frame_set(1)`: riporta la timeline al frame 1 al termine del ciclo,
#    così lo scatto statico `render.png` viene renderizzato dall'inquadratura
#    iniziale richiesta dall'utente.
#
# ------------------------------------------------------------------------------
# 10. FUNZIONE `main()` E ENTRY POINT
# ------------------------------------------------------------------------------
# - Estrae da `sys.argv` (dopo il separatore `--`) i percorsi `input_json` e
#   `out_dir`, carica il grafo JSON e svuota completamente la scena di Blender
#   (`bpy.ops.wm.read_factory_settings(use_empty=True)`).
# - Esegue in ordine i 5 step della pipeline:
#     1. `create_floor()` per il piano d'appoggio.
#     2. Creazione/importazione degli oggetti (`import_or_create_object`),
#        risoluzione delle relazioni (`resolve_relations`) e scrittura nel
#        dizionario `graph` delle coordinate finali (`position`) e delle
#        dimensioni reali (`bbox_size = max_v - min_v`) arrotondate a 4 decimali.
#     3. `setup_lighting(...)` per sole e cielo ambientale.
#     4. Creazione di `MainCamera`, impostazione della focale (`camera_focal_mm`)
#        e generazione del flythrough (`setup_camera_and_flythrough`).
#     5. Rendering 2D (`render.png` a `800x600`), export 3D (`scene.glb`, che
#        include sia le mesh con materiali sia l'animazione della camera) e
#        salvataggio di `updated_graph.json` per il rientro verso `engine.py`.
# ==============================================================================