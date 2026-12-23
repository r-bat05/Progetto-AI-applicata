"""Pipeline FINTA (--pipeline mock): serve solo a provare il runner, senza Blender ne' LLM.

Non misura nulla del sistema vero: i risultati escono marcati `mode: "mock"`.
Gli errori sono iniettati con le stesse costanti di fixtures/mock_data.py:
- scene in FIXED_AT: al turno finale il primo render e' sbagliato, la correzione lo sistema
  (se il valore e' None non si sistema mai);
- FALSE_ALARM: il primo render e' giusto, ma il "VLM" lo boccia e la correzione lo rovina.
Il "VLM" finto e' un oracolo: controlla con geometry_eval le relazioni dichiarate nel grafo.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from ...contracts import (Action, AssetResult, SceneActionPlan, SceneGraph, SceneObject,
                          VLMFeedback)
from ..fixtures.mock_data import (DESCRIPTIONS, FALSE_ALARM, FIXED_AT, SIZES, _asset, corrupt,
                                  graph_for, layout, plan_between, write_glb, write_png)
from .geometry_eval import Box, check_relation
from .runner import Pipeline
from .schema import BenchmarkScene, load_dataset

_TAG = re.compile(r"t(\d+)_a(\d+)")
_LABEL_OF = {desc: label for label, desc in DESCRIPTIONS.items()}


def _label(object_id: str) -> str:
    return object_id.rsplit("_", 1)[0]


class _Mock:
    def __init__(self) -> None:
        self.scenes: dict[str, BenchmarkScene] = {s.scene_id: s for s in load_dataset().scenes}
        self._targets: dict[tuple[str, int], SceneGraph] = {}

    # ---- helpers -------------------------------------------------------------------------
    def _scene_turn(self, graph: SceneGraph, command: str) -> tuple[BenchmarkScene, int]:
        scene = self.scenes[graph.scene_id]
        for turn, spec in enumerate(scene.turns, 1):
            if spec.command == command:
                return scene, turn
        raise ValueError(f"{scene.scene_id}: comando non presente nel dataset: {command!r}")

    def _target(self, scene: BenchmarkScene, turn: int) -> SceneGraph:
        key = (scene.scene_id, turn)
        if key not in self._targets:
            previous = SceneGraph(scene_id=scene.scene_id) if turn == 1 else self._target(scene, turn - 1)
            self._targets[key] = graph_for(scene, scene.turns[turn - 1].expect, previous)
        return self._targets[key]

    @staticmethod
    def _should_break(scene_id: str, final: bool, attempt: int) -> bool:
        if not final:
            return False
        if scene_id == FALSE_ALARM:
            return attempt >= 1
        if scene_id in FIXED_AT:
            fixed_at = FIXED_AT[scene_id]
            return fixed_at is None or attempt < min(fixed_at, 1)
        return False

    # ---- le 5 funzioni della pipeline ----------------------------------------------------
    def plan_from_voice(self, command: str, graph: SceneGraph,
                        feedback: Optional[VLMFeedback] = None) -> SceneActionPlan:
        scene, turn = self._scene_turn(graph, command)
        if feedback is None:
            return plan_between(command, graph, self._target(scene, turn))
        by_id = {o.id: o for o in graph.objects}
        subjects = dict.fromkeys(text.split()[0] for text in feedback.failed_relations)
        actions = [Action(op="move_relative", object_id=s, relations=by_id[s].spatial_relations)
                   for s in subjects if s in by_id and by_id[s].spatial_relations]
        return SceneActionPlan(transcript=command, actions=actions)

    def resolve_asset(self, description: str) -> AssetResult:
        return _asset(_LABEL_OF.get(description, description))

    def apply_plan(self, graph: SceneGraph, plan: SceneActionPlan, resolver) -> SceneGraph:
        g = graph.model_copy(deep=True)
        for a in plan.actions:
            by_id = {o.id: o for o in g.objects}
            if a.op == "add_object":
                asset = resolver(a.description)
                g.objects = [o for o in g.objects if o.id != a.object_id] + [SceneObject(
                    id=a.object_id, description=a.description, mesh_path=asset.mesh_path,
                    material_preset=a.material_preset, spatial_relations=list(a.relations))]
            elif a.op == "remove_object":
                g.objects = [o for o in g.objects if o.id != a.object_id]
                for o in g.objects:
                    o.spatial_relations = [r for r in o.spatial_relations if r.target_id != a.object_id]
            elif a.op == "move_relative" and a.object_id in by_id:
                by_id[a.object_id].spatial_relations = list(a.relations)
            elif a.op == "set_material" and a.object_id in by_id:
                by_id[a.object_id].material_preset = a.material_preset
            elif a.op == "set_light":
                g.lighting_preset = a.lighting_preset
            elif a.op == "set_camera":
                if a.camera_focal_mm:
                    g.camera_focal_mm = a.camera_focal_mm
                if a.camera_height_delta:
                    x, y, z = g.camera_position
                    g.camera_position = (x, y, round(z + a.camera_height_delta, 3))
        return g

    def render_scene(self, graph: SceneGraph, output_dir: Path,
                     tag: str = "step") -> tuple[SceneGraph, Path, Path]:
        match = _TAG.fullmatch(tag)
        if not match:
            raise ValueError(f"tag non valido: {tag!r} (atteso t<turno>_a<tentativo>)")
        turn, attempt = int(match[1]), int(match[2])
        scene = self.scenes[graph.scene_id]
        labels = [_label(o.id) for o in graph.objects]
        relations = [(_label(o.id), r.relation, _label(r.target_id))
                     for o in graph.objects for r in o.spatial_relations]
        positions = layout(labels, relations)
        rendered = graph.model_copy(deep=True)
        for o in rendered.objects:
            o.position, o.bbox_size = positions[_label(o.id)], SIZES[_label(o.id)]
        if (self._should_break(scene.scene_id, turn == len(scene.turns), attempt)
                and any(o.spatial_relations for o in rendered.objects)):
            rendered, _ = corrupt(rendered)
        output_dir.mkdir(parents=True, exist_ok=True)
        png, glb = output_dir / f"{tag}.png", output_dir / f"{tag}.glb"
        write_png(png, rendered)
        write_glb(glb, rendered)
        return rendered, png, glb

    def verify_render(self, render_path: Path, user_prompt: str, graph: SceneGraph) -> VLMFeedback:
        scene = self.scenes[graph.scene_id]
        by_id = {o.id: o for o in graph.objects}
        failed = []
        for o in graph.objects:
            for r in o.spatial_relations:
                a, b = Box.of(o), Box.of(by_id[r.target_id]) if r.target_id in by_id else None
                if a is None or b is None or not check_relation(r.relation, a, b)[0]:
                    failed.append(f"{o.id} {r.relation} {r.target_id}")
        if not failed and scene.scene_id == FALSE_ALARM and user_prompt == scene.turns[-1].command:
            first = next((o, r) for o in graph.objects for r in o.spatial_relations)
            failed = [f"{first[0].id} {first[1].relation} {first[1].target_id}"]   # falso allarme
        if not failed:
            return VLMFeedback(is_valid=True)
        return VLMFeedback(
            is_valid=False, failed_relations=failed,
            fix_suggestion=f"Not satisfied: {failed[0]}. Use move_relative on {failed[0].split()[0]}.")


def mock_pipeline() -> Pipeline:
    mock = _Mock()
    return Pipeline(name="mock", plan_from_voice=mock.plan_from_voice, apply_plan=mock.apply_plan,
                    render_scene=mock.render_scene, resolve_asset=mock.resolve_asset,
                    verify_render=mock.verify_render)
