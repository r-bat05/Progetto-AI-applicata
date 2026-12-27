import json # per leggere/scrivere JSON
import math # per convertire gradi in radianti
import sys # per leggere gli argomenti da riga di comando
from pathlib import Path # per gestire i percorsi dei file in modo indipendente dal sistema operativo
import bpy # blender python
from mathutils import Matrix, Vector # ci serve per calcolare le bounding box degli oggetti nella scena 3D, i vettori come vedremo avranno 3 dimensioni
# Matrix invece serve per calcolare la trasformazione di un oggetto nello spazio 3D, ad esempio per applicare rotazioni o traslazioni.

# questi sono i preset dei materiali base che vengono assegnati agli oggetti in base alla loro descrizione o al preset specificato. Ogni preset contiene un colore RGBA, un valore di roughness e un valore di metallic.
MATERIAL_PRESETS = {
    "oak_wood": ((0.55, 0.36, 0.18, 1.0), 0.65, 0.0),
    "walnut_wood": ((0.24, 0.13, 0.07, 1.0), 0.60, 0.0),
    "brushed_brass": ((0.82, 0.66, 0.28, 1.0), 0.30, 0.88),
    "black_metal": ((0.08, 0.08, 0.09, 1.0), 0.35, 0.85),
    "white_plastic": ((0.90, 0.90, 0.90, 1.0), 0.40, 0.0),
    "gray_fabric": ((0.42, 0.43, 0.45, 1.0), 0.90, 0.0),
    "glass": ((0.75, 0.88, 0.96, 1.0), 0.08, 0.0),
}


def get_world_bbox(obj) -> tuple[Vector, Vector]: # calcola la bounding box dell'oggetto `obj` nel sistema di coordinate del mondo. Restituisce una tupla contenente due vettori: il minimo (min_v) e il massimo (max_v) della bounding box.
    bpy.context.view_layer.update()
    corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    min_v = Vector((min(c.x for c in corners), min(c.y for c in corners), min(c.z for c in corners))) # 3 dimensioni
    max_v = Vector((max(c.x for c in corners), max(c.y for c in corners), max(c.z for c in corners)))
    return min_v, max_v


def create_material(name: str, rgba: tuple[float, float, float, float], roughness: float = 0.5, metallic: float = 0.0): # crea un materiale in Blender con il nome specificato, il colore RGBA, il valore di roughness e il valore di metallic. Restituisce l'oggetto materiale creato.
    mat = bpy.data.materials.new(name=name) # crea un nuovo materiale con il nome specificato. Se il materiale esiste già, viene sovrascritto. Come si vede stiamo usando bpy.
    if mat.node_tree is None:
        mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Metallic"].default_value = metallic
    return mat # oggetto di bpy


def assign_material(obj, spec: dict): # assegna un materiale all'oggetto `obj` in base alle specifiche fornite nel dizionario `spec`. Se è presente un preset di materiale, viene utilizzato; altrimenti, viene assegnato un materiale base in base alla descrizione dell'oggetto.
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


def create_floor(): # crea un piano di pavimento nella scena 3D iniziale con dimensioni specificate e lo posiziona all'origine. Assegna un materiale al pavimento per simulare un aspetto realistico.
    bpy.ops.mesh.primitive_plane_add(size=12.0, location=(0.0, 0.0, 0.0))
    floor = bpy.context.active_object
    floor.name = "SceneFloor"
    floor.data.materials.append(create_material("Mat_Floor", (0.78, 0.76, 0.72, 1.0), roughness=0.85, metallic=0.0))


def load_and_normalize_glb(mesh_path: str, scale_factor: float): # carica un file GLB nella scena 3D, normalizza la scala e il pivot dell'oggetto, rimuove eventuali luci o camere incluse nel file e restituisce l'oggetto principale importato. Se il file non contiene mesh, crea un cubo segnaposto.
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=mesh_path) # importa il file GLB specificato nella scena 3D di Blender. Tutti gli oggetti importati vengono aggiunti alla scena corrente.
    imported = [o for o in bpy.data.objects if o not in before] # crea una lista di oggetti importati confrontando gli oggetti presenti nella scena prima e dopo l'importazione. In questo modo, possiamo identificare quali oggetti sono stati aggiunti dalla funzione di importazione.

    mesh_objs = [o for o in imported if o.type == "MESH"] # filtra gli oggetti importati per ottenere solo quelli di tipo "MESH", che rappresentano le mesh 3D effettive. Questi oggetti saranno quelli su cui verranno applicate le trasformazioni e le normalizzazioni.
    other_objs = [o for o in imported if o.type != "MESH"] # filtra gli oggetti importati per ottenere quelli che non sono di tipo "MESH", come luci, camere o nodi EMPTY. Questi oggetti verranno rimossi dalla scena, poiché non sono necessari per la rappresentazione della mesh principale.

    if not mesh_objs: # se non ci sono mesh importate, crea un cubo segnaposto nella scena e restituisce l'oggetto cubo. Questo garantisce che ci sia sempre almeno un oggetto nella scena, anche se il file GLB non conteneva mesh valide.
        for o in other_objs: # rimuove eventuali oggetti non mesh importati dalla scena, come luci o camere, per evitare conflitti o oggetti indesiderati nella scena finale.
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


def import_or_create_object(spec: dict): # importa un oggetto nella scena 3D in base alle specifiche fornite nel dizionario `spec`. Se è presente un percorso di mesh valido, importa il file GLB; altrimenti, crea un cubo segnaposto. Applica la scala, la rotazione e la posizione specificate, assegna un materiale e restituisce l'oggetto creato o importato.
    mesh_path = spec.get("mesh_path")
    s = float(spec.get("scale", 1.0))

    if mesh_path and Path(mesh_path).exists():
        obj = load_and_normalize_glb(mesh_path, s)
    else:
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        obj = bpy.context.active_object
        obj.data.transform(Matrix.Translation((0.0, 0.0, 0.5))) # sposta il cubo in modo che la base sia a z=0.0, invece che al centro dell'oggetto (z=0.5)
        desc = spec.get("description", "").lower()
        if "lamp" in desc:
            obj.scale = (0.25 * s, 0.25 * s, 0.4 * s)
        elif "desk" in desc or "table" in desc:
            obj.scale = (1.6 * s, 0.8 * s, 0.75 * s)
        else:
            obj.scale = (0.5 * s, 0.5 * s, 0.5 * s)

    obj.name = spec["id"]
    assign_material(obj, spec)

    # Applica la rotazione specificata nel dizionario `spec`
    rx, ry, rz = spec.get("rotation_deg", [0.0, 0.0, 0.0])
    obj.rotation_mode = "XYZ"
    obj.rotation_euler = (math.radians(rx), math.radians(ry), math.radians(rz))

    px, py, pz = spec.get("position", [0.0, 0.0, 0.0])
    obj.location = (px, py, pz)

    # Allinea la base dell'oggetto alla quota z (0.0 se non specificata)
    min_v, _ = get_world_bbox(obj)
    obj.location.z += max(0.0, pz) - min_v.z
    return obj


def resolve_relations(objects_map: dict, specs: list[dict]): # risolve le relazioni spaziali tra gli oggetti nella scena 3D in base alle specifiche fornite nel dizionario `specs`. Per ogni oggetto, verifica se ci sono relazioni definite e calcola la posizione dell'oggetto rispetto al target specificato. Le relazioni supportate includono "on_top_of", "left_of", "right_of", "next_to", "in_front_of" e "behind". La funzione aggiorna le posizioni degli oggetti nella scena in base alle relazioni definite.
    for spec in specs:
        relations = spec.get("spatial_relations") or []
        if not relations:
            continue
        obj = objects_map[spec["id"]]
        # Tolto px, py: prima venivano ri-sommati come offset e facevano derivare l'oggetto
        # Controlla se l'oggetto poggia su un supporto valido (es. una scrivania)
        has_support = any(
            r["relation"] == "on_top_of" and r["target_id"] in objects_map
            for r in relations
        )

        # Esegue prima "on_top_of" (fissa la quota d'appoggio) e poi le relazioni laterali
        for rel in sorted(relations, key=lambda r: r["relation"] != "on_top_of"):
            target = objects_map.get(rel["target_id"])
            if not target:
                continue

            t_min, t_max = get_world_bbox(target)
            o_min, o_max = get_world_bbox(obj)
            offset = float(rel.get("offset_m", 0.05))
            kind = rel["relation"]

            # Convenzioni assi contracts.py: +X destra, -X sinistra, -Y davanti, +Y dietro, +Z alto
            if kind == "on_top_of":
                # Centra su X/Y solo se l'oggetto è fuori dal piano del target; altrimenti tiene la sua X/Y
                inside = t_min.x <= obj.location.x <= t_max.x and t_min.y <= obj.location.y <= t_max.y
                if not inside:
                    obj.location.x = (t_min.x + t_max.x) / 2.0
                    obj.location.y = (t_min.y + t_max.y) / 2.0
                obj.location.z += t_max.z - o_min.z
                continue  # passa alla relazione successiva senza entrare nel blocco laterale

            # Relazioni laterali: se non c'è un "on_top_of", porta l'oggetto alla stessa altezza del target
            if not has_support:
                obj.location.z += t_min.z - o_min.z

            # Nota: qui è "if" (non più "elif"), perché "on_top_of" fa già "continue"
            if kind == "left_of":
                obj.location.x += (t_min.x - offset) - o_max.x
            elif kind == "right_of" or kind == "next_to":
                obj.location.x += (t_max.x + offset) - o_min.x
            elif kind == "in_front_of":
                obj.location.y += (t_min.y - offset) - o_max.y
            elif kind == "behind":
                obj.location.y += (t_max.y + offset) - o_min.y

def setup_lighting(preset: str): # imposta l'illuminazione della scena 3D in base al preset specificato. Crea una luce principale di tipo "SUN" e un mondo con uno sfondo colorato. I preset disponibili includono "morning_sun", "midday", "evening_warm", "night" e "studio". Ogni preset definisce l'energia della luce, il colore della luce solare, il colore dello sfondo e la forza dello sfondo.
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


def setup_camera_and_flythrough(cam_obj, cam_data, graph: dict): # imposta la posizione, l'orientamento e il percorso della telecamera nella scena 3D in base alle specifiche fornite nel dizionario `graph`. La funzione legge la posizione della telecamera, il punto di destinazione e la lunghezza focale dal grafo della scena. Se sono presenti keyframe per il flythrough, li applica alla telecamera, creando un'animazione della telecamera lungo il percorso definito dai keyframe.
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


def main(): # funzione principale che viene eseguita quando lo script viene eseguito come programma autonomo. Legge gli argomenti da riga di comando, carica il grafo della scena da un file JSON, crea la scena 3D in Blender, importa o crea gli oggetti, risolve le relazioni spaziali tra gli oggetti, imposta l'illuminazione e la telecamera, esegue il rendering della scena e salva i risultati (immagine PNG, file GLB e JSON aggiornato) nella directory di output specificata.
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

