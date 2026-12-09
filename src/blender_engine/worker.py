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


def import_or_create_object(spec: dict):
    mesh_path = spec.get("mesh_path")
    s = float(spec.get("scale", 1.0))

    if mesh_path and Path(mesh_path).exists():
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=mesh_path)
        imported = [o for o in bpy.data.objects if o not in before]
        mesh_objs = [o for o in imported if o.type == "MESH"]
        obj = mesh_objs[0] if mesh_objs else imported[0]
        obj.scale = (s, s, s)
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
    if preset == "night":
        l_data.energy = 1.2
        l_data.color = (0.7, 0.8, 1.0)
    else:  # morning_sun default
        l_data.energy = 3.5
        l_data.color = (1.0, 0.92, 0.8)

    l_obj = bpy.data.objects.new(name="MainLight", object_data=l_data)
    bpy.context.collection.objects.link(l_obj)
    l_obj.location = (4.0, -3.0, 5.0)
    direction = Vector((0.0, 0.0, 0.0)) - l_obj.location
    l_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def main():
    argv = sys.argv[sys.argv.index("--") + 1 :]
    input_json = Path(argv[0])
    out_dir = Path(argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)

    graph = json.loads(input_json.read_text(encoding="utf-8"))
    bpy.ops.wm.read_factory_settings(use_empty=True)

    # 1. Oggetti e relazioni spaziali
    objects_map = {}
    for spec in graph["objects"]:
        objects_map[spec["id"]] = import_or_create_object(spec)
    resolve_relations(objects_map, graph["objects"])

    # Aggiorna le coordinate finali nel JSON di output
    for spec in graph["objects"]:
        obj = objects_map[spec["id"]]
        spec["position"] = [
            round(obj.location.x, 4),
            round(obj.location.y, 4),
            round(obj.location.z, 4),
        ]

    # 2. Luci
    setup_lighting(graph.get("lighting_preset", "morning_sun"))

    # 3. Camera
    cam_data = bpy.data.cameras.new("MainCamera")
    cam_data.lens = float(graph.get("camera_focal_mm", 35.0))
    cam_obj = bpy.data.objects.new("MainCamera", cam_data)
    bpy.context.collection.objects.link(cam_obj)

    cp = graph.get("camera_position", [3.0, -3.0, 2.0])
    ct = graph.get("camera_target", [0.0, 0.0, 0.8])
    cam_obj.location = (cp[0], cp[1], cp[2])
    direction = Vector((ct[0], ct[1], ct[2])) - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = cam_obj

    # 4. Export PNG e GLB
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