import json
import math
import sys
from pathlib import Path
import bpy
from mathutils import Vector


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


def assign_procedural_material(obj, spec: dict):
    # Non sovrascrive materiali/texture già presenti su un eventuale .glb importato
    if not hasattr(obj, "data") or obj.data is None or len(obj.data.materials) > 0:
        return

    hint = f"{spec.get('material', '')} {spec.get('description', '')}".lower()

    if any(k in hint for k in ("wood", "wooden", "legno", "desk", "table")):
        mat = create_material(f"Mat_{spec['id']}", (0.36, 0.20, 0.09, 1.0), roughness=0.65, metallic=0.0)
    elif any(k in hint for k in ("metal", "steel", "iron", "brass", "lamp")):
        mat = create_material(f"Mat_{spec['id']}", (0.80, 0.65, 0.28, 1.0), roughness=0.30, metallic=0.85)
    elif any(k in hint for k in ("glass", "window", "vetro")):
        mat = create_material(f"Mat_{spec['id']}", (0.72, 0.86, 0.95, 1.0), roughness=0.10, metallic=0.0)
    elif any(k in hint for k in ("green", "verde", "plant")):
        mat = create_material(f"Mat_{spec['id']}", (0.15, 0.45, 0.18, 1.0), roughness=0.70, metallic=0.0)
    elif any(k in hint for k in ("red", "rosso")):
        mat = create_material(f"Mat_{spec['id']}", (0.70, 0.12, 0.12, 1.0), roughness=0.50, metallic=0.0)
    elif any(k in hint for k in ("blue", "blu")):
        mat = create_material(f"Mat_{spec['id']}", (0.12, 0.25, 0.70, 1.0), roughness=0.50, metallic=0.0)
    elif any(k in hint for k in ("black", "nero")):
        mat = create_material(f"Mat_{spec['id']}", (0.08, 0.08, 0.08, 1.0), roughness=0.45, metallic=0.0)
    else:
        mat = create_material(f"Mat_{spec['id']}", (0.75, 0.75, 0.75, 1.0), roughness=0.60, metallic=0.0)

    obj.data.materials.append(mat)


def create_floor():
    bpy.ops.mesh.primitive_plane_add(size=12.0, location=(0.0, 0.0, 0.0))
    floor = bpy.context.active_object
    floor.name = "SceneFloor"
    floor_mat = create_material("Mat_Floor", (0.78, 0.76, 0.72, 1.0), roughness=0.85, metallic=0.0)
    floor.data.materials.append(floor_mat)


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

    # Unisce tutte le sott parti in un'unica mesh
    if len(mesh_objs) > 1:
        bpy.ops.object.join()
    obj = bpy.context.active_object

    # Normalizza la dimensione massima a 1.0 m * scale_factor
    min_v, max_v = get_world_bbox(obj)
    size = max_v - min_v
    max_dim = max(size.x, size.y, size.z)
    if max_dim > 1e-6:
        norm_factor = scale_factor / max_dim
        obj.scale = (
            obj.scale.x * norm_factor,
            obj.scale.y * norm_factor,
            obj.scale.z * norm_factor,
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
    bpy.ops.object.transform_apply(location=True, rotation=False, scale=True)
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
    assign_procedural_material(obj, spec)

    rx, ry, rz = spec.get("rotation_deg", [0.0, 0.0, 0.0])
    obj.rotation_euler = (math.radians(rx), math.radians(ry), math.radians(rz))

    px, py, pz = spec.get("position", [0.0, 0.0, 0.0])
    obj.location = (px, py, pz)

    # Appoggia la base della mesh alla quota z richiesta
    min_v, _ = get_world_bbox(obj)
    obj.location.z += pz - min_v.z
    return obj

def resolve_relations(objects_map: dict, specs: list[dict]):
    for spec in specs:
        rel = spec.get("spatial_relation")
        if not rel:
            continue
        obj = objects_map[spec["id"]]
        target = objects_map.get(rel["target_id"])
        if not target:
            continue

        t_min, t_max = get_world_bbox(target)
        o_min, o_max = get_world_bbox(obj)
        offset = 0.05

        kind = rel["relation"]
        if kind == "on_top_of":
            obj.location.x = (t_min.x + t_max.x) / 2
            obj.location.y = (t_min.y + t_max.y) / 2
            obj.location.z += t_max.z - o_min.z
        elif kind == "left_of":
            obj.location.x += (t_min.x - offset) - o_max.x
        elif kind == "right_of":
            obj.location.x += (t_max.x + offset) - o_min.x
        elif kind == "next_to":
            obj.location.x += (t_max.x + offset) - o_min.x
        elif kind == "in_front_of":
            obj.location.y += (t_min.y - offset) - o_max.y


def setup_lighting(preset: str):
    l_data = bpy.data.lights.new(name="MainLight", type="SUN")
    if preset in ("night", "evening"):
        l_data.energy = 1.2
        l_data.color = (0.65, 0.78, 1.0)
        bg_color, bg_strength = (0.04, 0.06, 0.12), 0.35
    elif preset == "studio":
        l_data.energy = 4.0
        l_data.color = (1.0, 1.0, 1.0)
        bg_color, bg_strength = (0.28, 0.28, 0.28), 0.85
    else:  # morning_sun default
        l_data.energy = 3.5
        l_data.color = (1.0, 0.92, 0.8)
        bg_color, bg_strength = (0.20, 0.25, 0.32), 0.65

    l_obj = bpy.data.objects.new(name="MainLight", object_data=l_data)
    bpy.context.collection.objects.link(l_obj)
    l_obj.location = (4.0, -3.0, 5.0)
    direction = Vector((0.0, 0.0, 0.0)) - l_obj.location
    l_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    # Luce ambientale soffusa del cielo per evitare ombre completamente nere
    world = bpy.data.worlds.new("SceneWorld")
    bpy.context.scene.world = world
    if world.node_tree:
        bg = world.node_tree.nodes.get("Background")
        if bg:
            bg.inputs["Color"].default_value = (*bg_color, 1.0)
            bg.inputs["Strength"].default_value = bg_strength
    else:
        world.color = bg_color

def setup_camera_and_flythrough(cam_obj, cp: list[float], ct: list[float], mode: str):
    scene = bpy.context.scene
    cp_vec = Vector((cp[0], cp[1], cp[2]))
    ct_vec = Vector((ct[0], ct[1], ct[2]))

    cam_obj.location = cp_vec
    direction = ct_vec - cp_vec
    prev_euler = direction.to_track_quat("-Z", "Y").to_euler()
    cam_obj.rotation_euler = prev_euler

    if mode not in ("orbit", "true", "True"):
        return

    num_frames = 60
    scene.frame_start = 1
    scene.frame_end = num_frames
    scene.render.fps = 24

    dx = cp_vec.x - ct_vec.x
    dy = cp_vec.y - ct_vec.y
    radius = max(math.hypot(dx, dy), 2.5)
    start_angle = math.atan2(dy, dx)

    for frame in range(1, num_frames + 1):
        angle = start_angle + ((frame - 1) / num_frames) * 2.0 * math.pi
        cam_obj.location = (
            ct_vec.x + radius * math.cos(angle),
            ct_vec.y + radius * math.sin(angle),
            cp_vec.z,
        )
        direction = ct_vec - cam_obj.location
        euler = direction.to_track_quat("-Z", "Y").to_euler("XYZ", prev_euler)
        cam_obj.rotation_euler = euler
        prev_euler = euler

        cam_obj.keyframe_insert(data_path="location", frame=frame)
        cam_obj.keyframe_insert(data_path="rotation_euler", frame=frame)

    # Riporta la camera al frame iniziale per lo scatto statico render.png
    scene.frame_set(1)

def main():
    argv = sys.argv[sys.argv.index("--") + 1 :]
    input_json = Path(argv[0])
    out_dir = Path(argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)

    graph = json.loads(input_json.read_text(encoding="utf-8"))
    bpy.ops.wm.read_factory_settings(use_empty=True)

    # 1. Pavimento
    create_floor()

    # 2. Oggetti e relazioni spaziali
    objects_map = {}
    for spec in graph["objects"]:
        objects_map[spec["id"]] = import_or_create_object(spec)
    resolve_relations(objects_map, graph["objects"])

    # Aggiorna coordinate e dimensioni reali (bbox_size) nel JSON di output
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

    # 3. Luci e cielo ambientale
    setup_lighting(graph.get("lighting_preset", "morning_sun"))

    # 4. Camera e animazione Flythrough
    cam_data = bpy.data.cameras.new("MainCamera")
    cam_data.lens = float(graph.get("camera_focal_mm", 35.0))
    cam_obj = bpy.data.objects.new("MainCamera", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj

    cp = graph.get("camera_position", [3.0, -3.0, 2.0])
    ct = graph.get("camera_target", [0.0, 0.0, 0.8])
    flythrough_mode = str(graph.get("flythrough", graph.get("camera_flythrough", "orbit")))
    setup_camera_and_flythrough(cam_obj, cp, ct, flythrough_mode)

    # 5. Export PNG e GLB
    png_path = out_dir / "render.png"
    glb_path = out_dir / "scene.glb"
    updated_json_path = out_dir / "updated_graph.json"

    scene = bpy.context.scene
    scene.render.resolution_x = 800
    scene.render.resolution_y = 600
    scene.render.filepath = str(png_path)
    bpy.ops.render.render(write_still=True)
    bpy.ops.export_scene.gltf(filepath=str(glb_path), export_format="GLB")
    updated_json_path.write_text(json.dumps(graph, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()