"""Rigenera i mock: uv run python mocks/_generate.py"""
import json
import struct
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.contracts import SceneGraph, SceneObject, SpatialRelation, VLMFeedback

M = Path(__file__).resolve().parent
MESH = "mocks/dummy_asset.glb"   # relativo alla radice, con "/"
SIDE = 0.3                       # lato del cubo in metri
HALF = SIDE / 2

# Scena Blender: Z verso l'alto, position = centro della base (vedi contracts.py)
g = SceneGraph(scene_id="demo_study", objects=[
    SceneObject(id="desk_01", description="wooden desk", mesh_path=MESH,
                position=(0.0, 0.0, 0.0), scale=2.5, bbox_size=(0.75, 0.75, 0.75)),
    SceneObject(id="lamp_01", description="vintage brass desk lamp", mesh_path=MESH,
                position=(0.2, 0.0, 0.75), scale=1.0, bbox_size=(SIDE, SIDE, SIDE),
                spatial_relations=[SpatialRelation(relation="on_top_of", target_id="desk_01")]),
])
(M / "sample_scene_graph.json").write_text(g.model_dump_json(indent=2), encoding="utf-8")

feedback = VLMFeedback(
    is_valid=False, failed_relations=["lamp_01 on_top_of desk_01"],
    fix_suggestion="La lampada non e' sopra la scrivania: alzarla sulla superficie.")
(M / "sample_vlm_feedback.json").write_text(feedback.model_dump_json(indent=2), encoding="utf-8")

# Cubo glb minimale: Y verso l'alto nel file, origine al centro della base (Y da 0 a SIDE)
pos = [(-HALF, 0.0, -HALF), (HALF, 0.0, -HALF), (HALF, SIDE, -HALF), (-HALF, SIDE, -HALF),
       (-HALF, 0.0, HALF), (HALF, 0.0, HALF), (HALF, SIDE, HALF), (-HALF, SIDE, HALF)]
idx = [0,2,1,0,3,2, 4,5,6,4,6,7, 0,1,5,0,5,4, 2,3,7,2,7,6, 1,2,6,1,6,5, 3,0,4,3,4,7]
b = b"".join(struct.pack("<3f", *p) for p in pos) + struct.pack("<36H", *idx)
js = json.dumps({"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
  "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
  "accessors": [{"bufferView": 0, "componentType": 5126, "count": 8, "type": "VEC3",
                 "min": [-HALF, 0.0, -HALF], "max": [HALF, SIDE, HALF]},
                {"bufferView": 1, "componentType": 5123, "count": 36, "type": "SCALAR"}],
  "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 96, "target": 34962},
                  {"buffer": 0, "byteOffset": 96, "byteLength": 72, "target": 34963}],
  "buffers": [{"byteLength": len(b)}]}).encode()
js += b" " * (-len(js) % 4)
glb = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(b)) \
    + struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(b), 0x004E4942) + b
(M / "dummy_asset.glb").write_bytes(glb)

# png di prova (gradiente)
w, h = 320, 180
raw = b"".join(b"\x00" + bytes(v for x in range(w) for v in (x * 255 // w, y * 255 // h, 140)) for y in range(h))


def chunk(t: bytes, d: bytes) -> bytes:
    return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))


(M / "sample_render.png").write_bytes(
    b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
print("mock generati")