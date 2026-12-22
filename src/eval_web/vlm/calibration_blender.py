"""Genera il set di calibrazione del giudice VLM (render + calibration.json).

Gira DENTRO Blender (o con il modulo `bpy`), quindi usa solo stdlib e bpy:
    blender --background --python-exit-code 1 --python calibration_blender.py -- OUT_DIR
    python calibration_blender.py OUT_DIR --engine cycles      (con `pip install bpy`)
La verita' e' nota per costruzione: le posizioni sono scritte a mano qui sotto.
"""
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

# oggetto: (descrizione, colore RGBA, bbox_size)
SHAPES = {
    "table": ("wooden table", (0.36, 0.20, 0.08, 1), (1.2, 0.8, 0.75)),
    "cube": ("red cube", (0.75, 0.03, 0.02, 1), (0.30, 0.30, 0.30)),
    "sphere": ("blue sphere", (0.02, 0.10, 0.75, 1), (0.32, 0.32, 0.32)),
    "cylinder": ("green cylinder", (0.02, 0.45, 0.05, 1), (0.22, 0.22, 0.45)),
    "cone": ("yellow cone", (0.90, 0.65, 0.01, 1), (0.32, 0.32, 0.40)),
}
TARGET = (0.0, 0.0, 0.6)
RADIUS, HEIGHT, FOCAL = 4.0, 2.2, 35.0
ON, NEXT, LEFT, RIGHT, FRONT, BEHIND = (
    "on_top_of", "next_to", "left_of", "right_of", "in_front_of", "behind")


def case(cid, prompt, objects, relations, orbit=0, hidden=(), missing_names=()):
    """objects: {nome: (x, y, z base)}; relations: [(soggetto, relazione, target, vero?)]."""
    return dict(cid=cid, prompt=prompt, objects=objects, relations=relations, orbit=orbit,
                hidden=list(hidden), missing_names=list(missing_names))


T0 = (0, 0, 0)
CASES = [
    case("c01", "Un cubo rosso sopra il tavolo di legno.", {"table": T0, "cube": (0, 0, .75)},
         [("cube", ON, "table", True)]),
    case("c02", "Un cubo rosso sopra il tavolo di legno.", {"table": (-.3, 0, 0), "cube": (.85, -.2, 0)},
         [("cube", ON, "table", False)]),
    case("c03", "Una sfera blu a sinistra del cubo rosso.", {"sphere": (-.7, 0, 0), "cube": (.5, 0, 0)},
         [("sphere", LEFT, "cube", True)]),
    case("c04", "Una sfera blu a sinistra del cubo rosso.", {"sphere": (.7, 0, 0), "cube": (-.5, 0, 0)},
         [("sphere", LEFT, "cube", False)]),
    case("c05", "Un cilindro verde a destra del tavolo e una sfera blu a sinistra del tavolo.",
         {"table": T0, "cylinder": (1.0, 0, 0), "sphere": (-1.0, 0, 0)},
         [("cylinder", RIGHT, "table", True), ("sphere", LEFT, "table", True)]),
    case("c06", "Il cilindro verde dietro il tavolo, il cubo rosso sopra il tavolo.",
         {"table": T0, "cylinder": (.2, -.85, 0), "cube": (0, 0, .75)},
         [("cylinder", BEHIND, "table", False), ("cube", ON, "table", True)]),
    case("c07", "Il cubo rosso a sinistra della sfera blu.", {"cube": (-.7, -.35, 0), "sphere": (.5, .35, 0)},
         [("cube", LEFT, "sphere", True)], orbit=90),
    case("c08", "La sfera blu a sinistra del cubo rosso.", {"cube": (-.7, -.35, 0), "sphere": (.5, .35, 0)},
         [("sphere", LEFT, "cube", False)], orbit=90),
    case("c09", "Il cubo rosso a sinistra della sfera blu.", {"cube": (-.6, 0, 0), "sphere": (.6, 0, 0)},
         [("cube", LEFT, "sphere", True)], orbit=180),
    case("c10", "Il cilindro verde davanti al cubo rosso.", {"cylinder": (.25, -.6, 0), "cube": (-.25, .4, 0)},
         [("cylinder", FRONT, "cube", True)], orbit=180),
    case("c11", "Il cilindro verde davanti al cubo rosso.", {"cylinder": (-.25, .6, 0), "cube": (.25, -.4, 0)},
         [("cylinder", FRONT, "cube", False)], orbit=180),
    case("c12", "Il cubo rosso a destra della sfera blu.", {"cube": (.7, .1, 0), "sphere": (-.5, -.1, 0)},
         [("cube", RIGHT, "sphere", True)], orbit=45),
    case("c13", "Un cilindro verde vicino al cubo rosso.", {"cube": (-.2, 0, 0), "cylinder": (.2, 0, 0)},
         [("cylinder", NEXT, "cube", True)]),
    case("c14", "Un cilindro verde vicino al cubo rosso.", {"cube": (-1.4, .4, 0), "cylinder": (1.4, -.4, 0)},
         [("cylinder", NEXT, "cube", False)]),
    case("c15", "Un cubo rosso sopra il tavolo di legno.", {"table": T0, "cube": (0, 0, .75)},
         [("cube", ON, "table", False)], hidden=["cube"]),
    case("c16", "Un tavolo di legno con sopra un cono giallo.", {"table": T0}, [],
         missing_names=["yellow cone"]),
    case("c17", "Un cono giallo sul tavolo e una sfera blu dietro al tavolo.",
         {"table": T0, "cone": (.25, 0, .75), "sphere": (.85, .9, 0)},
         [("cone", ON, "table", True), ("sphere", BEHIND, "table", True)]),
    case("c18", "Un cubo rosso sopra il tavolo di legno.", {"table": T0, "cube": (0, -.1, 0)},
         [("cube", ON, "table", False)]),
    case("c19", "La sfera blu a destra del cubo rosso.", {"sphere": (-.6, 0, 0), "cube": (.6, 0, 0)},
         [("sphere", RIGHT, "cube", False)], orbit=45),
]


def camera_position(orbit_deg):
    a = math.radians(-90 + orbit_deg)
    return (round(RADIUS * math.cos(a), 4), round(RADIUS * math.sin(a), 4), HEIGHT)


def material(name, rgba, roughness=0.6):
    mat = bpy.data.materials.new(name)
    if mat.node_tree is None:
        mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = roughness
    return mat


def box(size, location, mat):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=location)
    obj = bpy.context.active_object
    obj.data.transform(Matrix.Diagonal((*size, 1.0)))
    obj.data.materials.append(mat)


def build_shape(name, pos):
    desc, color, (w, d, h) = SHAPES[name]
    mat = material(name, color)
    x, y, z = pos
    if name == "table":
        box((w, d, 0.06), (x, y, z + h - 0.03), mat)
        for sx in (-1, 1):
            for sy in (-1, 1):
                box((0.07, 0.07, h - 0.06), (x + sx * (w / 2 - 0.06), y + sy * (d / 2 - 0.06), z + (h - 0.06) / 2), mat)
        return
    if name == "cube":
        box((w, d, h), (x, y, z + h / 2), mat)
        return
    if name == "sphere":
        bpy.ops.mesh.primitive_uv_sphere_add(radius=w / 2, location=(x, y, z + h / 2))
        bpy.ops.object.shade_smooth()
    elif name == "cylinder":
        bpy.ops.mesh.primitive_cylinder_add(radius=w / 2, depth=h, location=(x, y, z + h / 2))
    else:
        bpy.ops.mesh.primitive_cone_add(radius1=w / 2, depth=h, location=(x, y, z + h / 2))
    bpy.context.active_object.data.materials.append(mat)


def build_environment(cam_pos, engine):
    scene = bpy.context.scene
    bpy.ops.mesh.primitive_plane_add(size=12.0)
    bpy.context.active_object.data.materials.append(material("floor", (0.55, 0.53, 0.50, 1), 0.85))

    sun = bpy.data.lights.new("sun", "SUN")
    sun.energy = 3.0
    sun_obj = bpy.data.objects.new("sun", sun)
    scene.collection.objects.link(sun_obj)
    sun_obj.rotation_euler = (math.radians(40), math.radians(25), 0)

    world = bpy.data.worlds.new("world")
    if world.node_tree is None:
        world.use_nodes = True
    background = world.node_tree.nodes.get("Background")
    background.inputs["Color"].default_value = (0.5, 0.55, 0.65, 1)
    background.inputs["Strength"].default_value = 0.6
    scene.world = world

    camera = bpy.data.cameras.new("camera")
    camera.lens = FOCAL
    cam = bpy.data.objects.new("camera", camera)
    scene.collection.objects.link(cam)
    cam.location = cam_pos
    cam.rotation_euler = (Vector(TARGET) - Vector(cam_pos)).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam

    scene.render.resolution_x, scene.render.resolution_y = 800, 600
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.compression = 90
    if engine == "cycles":
        scene.render.engine = "CYCLES"
        scene.cycles.samples = 24
        scene.cycles.use_denoising = True


def scene_graph(c, cam_pos):
    def oid(name):
        return f"{name}_01"

    objects = []
    for name, pos in c["objects"].items():
        desc, _, size = SHAPES[name]
        objects.append({
            "id": oid(name), "description": desc, "position": list(pos), "bbox_size": list(size),
            "spatial_relations": [{"relation": r, "target_id": oid(t)}
                                  for s, r, t, _ in c["relations"] if s == name],
        })
    return {"scene_id": c["cid"], "camera_position": list(cam_pos), "camera_target": list(TARGET),
            "camera_focal_mm": FOCAL, "objects": objects}


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    out_dir = Path(argv[0]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = argv[argv.index("--engine") + 1] if "--engine" in argv else "eevee"
    only = argv[argv.index("--only") + 1].split(",") if "--only" in argv else None

    manifest = []
    for c in CASES:
        cam_pos = camera_position(c["orbit"])
        manifest.append({
            "case_id": c["cid"], "image": f"{c['cid']}.png", "user_prompt": c["prompt"],
            "graph": scene_graph(c, cam_pos),
            "truth": {
                "relations": [{"subject": f"{s}_01", "relation": r, "target": f"{t}_01", "holds": ok}
                              for s, r, t, ok in c["relations"]],
                "missing_ids": [f"{n}_01" for n in c["hidden"]],
                "missing_names": c["missing_names"],
            },
        })
        if only and c["cid"] not in only:
            continue
        bpy.ops.wm.read_factory_settings(use_empty=True)
        build_environment(cam_pos, engine)
        for name, pos in c["objects"].items():
            if name not in c["hidden"]:
                build_shape(name, pos)
        bpy.context.scene.render.filepath = str(out_dir / f"{c['cid']}.png")
        bpy.ops.render.render(write_still=True)

    (out_dir / "calibration.json").write_text(
        json.dumps({"cases": manifest}, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
