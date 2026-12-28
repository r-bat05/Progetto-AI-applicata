"""Controllo del posizionamento del Modulo A (richiede il suo codice e Blender).

Tre render consecutivi della stessa scena: il grafo di uno e' l'ingresso del successivo,
come succede nei turni veri.
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Callable, Optional

from ..contracts import SceneGraph, SceneObject, SpatialRelation

TOL = 0.01


def probe_scene() -> SceneGraph:
    # scrivania lontana dall'origine: e' li' che la deriva di on_top_of si vede
    return SceneGraph(scene_id="probe", objects=[
        SceneObject(id="desk_01", description="wooden desk", position=(1.0, 0.0, 0.0)),
        SceneObject(id="lamp_01", description="desk lamp",
                    spatial_relations=[SpatialRelation(relation="on_top_of", target_id="desk_01")]),
    ])


def run_probe(render: Callable, out_dir: Optional[Path] = None) -> list[tuple[str, bool, str]]:
    """render: render_scene(graph, output_dir, tag). -> [(controllo, superato, dettaglio)]."""
    out = Path(out_dir or tempfile.mkdtemp(prefix="probe_"))
    first = render(probe_scene(), out, "r1")[0]
    if any(o.bbox_size is None for o in first.objects):
        raise RuntimeError("bbox_size assente: render_scene e' ancora lo stub, fai prima il merge del Modulo A")
    second = render(first, out, "r2")[0]
    moved = second.model_copy(deep=True)
    moved.objects[1].spatial_relations = [SpatialRelation(relation="left_of", target_id="desk_01")]
    third = render(moved, out, "r3")[0]

    desk, lamp = first.objects
    top = desk.position[2] + desk.bbox_size[2]
    drift = max(abs(a - b) for x, y in zip(first.objects, second.objects)
                for a, b in zip(x.position, y.position))
    lamp_z = third.objects[1].position[2]
    return [
        ("pivot alla base (scrivania a terra)", abs(desk.position[2]) < TOL, f"z = {desk.position[2]:.3f}"),
        ("lampada appoggiata sulla scrivania", abs(lamp.position[2] - top) < TOL,
         f"z = {lamp.position[2]:.3f}, piano = {top:.3f}"),
        ("secondo render identico al primo", drift < TOL, f"spostamento massimo = {drift:.3f} m"),
        ("lampada tolta dalla scrivania torna a terra", abs(lamp_z) < TOL, f"z = {lamp_z:.3f}"),
    ]
