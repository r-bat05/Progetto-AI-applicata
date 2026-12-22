import json
import struct

import pytest

from src.contracts import RunLog
from src.eval_web.benchmark.schema import load_dataset
from src.eval_web.fixtures.mock_data import FALSE_ALARM, FIXED_AT, generate, oid
from src.eval_web.paths import REPO_ROOT

from .helpers import holds


@pytest.fixture(scope="module")
def batch(tmp_path_factory):
    return generate(tmp_path_factory.mktemp("runs"))


def logs(batch, mode, scene_id):
    text = (batch / mode / scene_id / "log.jsonl").read_text(encoding="utf-8")
    return [RunLog.model_validate_json(line) for line in text.splitlines()]


def satisfied(graph, relations):
    objects = {o.id: o for o in graph.objects}
    return [holds(r.relation, objects[oid(r.subject)].position, objects[oid(r.subject)].bbox_size,
                  objects[oid(r.target)].position, objects[oid(r.target)].bbox_size) for r in relations]


def test_layout_matches_ground_truth_except_injected_errors(batch):
    for scene in load_dataset().scenes:
        for mode in ("baseline", "verified"):
            last = logs(batch, mode, scene.scene_id)[-1]
            expected_ok = (scene.scene_id not in FIXED_AT if mode == "baseline" else
                           FIXED_AT.get(scene.scene_id, 0) is not None and scene.scene_id != FALSE_ALARM)
            assert all(satisfied(last.graph_after, scene.final.relations)) is expected_ok, (scene.scene_id, mode)


def test_logs_are_coherent(batch):
    for path in batch.rglob("log.jsonl"):
        entries = logs(batch, path.parent.parent.name, path.parent.name)
        assert entries[0].graph_before.objects == []
        for previous, current in zip(entries, entries[1:]):
            assert current.graph_before == previous.graph_after
        for entry in entries:
            assert (REPO_ROOT / entry.render_path).read_bytes().startswith(b"\x89PNG")
            magic, version, length = struct.unpack("<4sII", (REPO_ROOT / entry.glb_path).read_bytes()[:12])
            assert (magic, version, length) == (b"glTF", 2, (REPO_ROOT / entry.glb_path).stat().st_size)
            assert (entry.vlm_feedback is None) is not entry.verification_enabled
    assert json.loads((batch / "batch.json").read_text())["mode"] == "mock"


def test_generation_is_deterministic(batch, tmp_path):
    again = generate(tmp_path)
    for name in ("t1_a0.png", "t1_a0.glb"):
        assert (again / "verified/S09" / name).read_bytes() == (batch / "verified/S09" / name).read_bytes()
