import json
import shutil

import pytest

from src.contracts import RunLog
from src.eval_web.benchmark.batch_files import append_status
from src.eval_web.fixtures.mock_data import generate
from src.eval_web.site.deliverable import make_deliverable
from src.eval_web.vlm.judge import SKIPPED_PREFIX


@pytest.fixture(scope="module")
def mock_batch(tmp_path_factory):
    return generate(tmp_path_factory.mktemp("runs"))


@pytest.fixture
def batch(mock_batch, tmp_path):
    """Copia dei dati finti marcata come reale, per provare i controlli."""
    copy = tmp_path / "batch"
    shutil.copytree(mock_batch, copy)
    (copy / "batch.json").write_text(json.dumps({"mode": "real", "vlm_model": "m"}), encoding="utf-8")
    return copy


def build(batch, tmp_path, demo=(), glb=frozenset(), **kwargs):
    return make_deliverable(batch, tmp_path / "out", demo, set(glb), tmp_path / "no_cal.json",
                            tmp_path / "no_clip.json", **kwargs)


def rows(batch, mode, scene_id):
    path = batch / mode / scene_id / "log.jsonl"
    return path, [RunLog.model_validate_json(x) for x in path.read_text(encoding="utf-8").splitlines()]


def refused(result, tmp_path, message):
    count, check = result
    assert count is None and not (tmp_path / "out").exists()
    assert any(message in e for e in check.errors), check.errors


def test_complete_real_batch_is_accepted(batch, tmp_path):
    count, check = build(batch, tmp_path, glb={"S21-ver-r1"})
    assert count == 60 and not check.errors
    assert (batch / "results.json").is_file() and (tmp_path / "out" / "index.html").is_file()
    text = (tmp_path / "out" / "data" / "sessions.js").read_text(encoding="utf-8")
    sessions = json.loads(text.split("=", 1)[1].strip().rstrip(";"))["sessions"]
    with_model = [s["id"] for s in sessions if any(t["view"]["glb"] for t in s["turns"])]
    assert with_model == ["S21-ver-r1"]                                     # solo quella scelta
    assert any("calibrazione" in w for w in check.warnings)
    assert any("CLIP" in w for w in check.warnings)


def test_mock_batch_is_refused(mock_batch, tmp_path):
    refused(build(mock_batch, tmp_path), tmp_path, "--pipeline real")


def test_missing_scene_is_refused(batch, tmp_path):
    shutil.rmtree(batch / "verified" / "S05")
    refused(build(batch, tmp_path), tmp_path, "S05 r1")


def test_silent_vlm_is_refused_even_if_failures_are_accepted(batch, tmp_path):
    path, entries = rows(batch, "verified", "S01")
    entries[-1].vlm_feedback.fix_suggestion = f"{SKIPPED_PREFIX}: spento"
    path.write_text("".join(e.model_dump_json() + "\n" for e in entries), encoding="utf-8")
    refused(build(batch, tmp_path, accept_failed=True), tmp_path, "VLM senza risposta")


def test_failed_runs_need_explicit_consent(batch, tmp_path):
    for scene in (batch / "baseline").iterdir():
        append_status(batch / "baseline" / "status.jsonl", {
            "run_id": f"{scene.name}-base-r1",
            "status": "failed" if scene.name == "S02" else "done", "reason": "piano non valido"})
    refused(build(batch, tmp_path), tmp_path, "S02-base-r1: piano non valido")
    count, check = build(batch, tmp_path, accept_failed=True)
    assert count == 60 and any("S02-base-r1" in w for w in check.warnings)


def test_unknown_glb_session_is_refused(batch, tmp_path):
    refused(build(batch, tmp_path, glb={"S99-ver-r1"}), tmp_path, "S99-ver-r1")


def demo_log(tmp_path, name, render):
    row = RunLog(run_id=name, turn=1, user_command="sposta la lampada", render_path=render)
    path = tmp_path / "demo" / f"{name}_turn1.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(row.model_dump_json(indent=2), encoding="utf-8")
    return path


def test_stub_session_is_refused(batch, tmp_path):
    path = demo_log(tmp_path, "aaaa", "C:\\repo\\mocks\\sample_render.png")
    refused(build(batch, tmp_path, demo=[path]), tmp_path, "segnaposto")


def test_overwritten_render_is_refused(batch, tmp_path):
    for name in ("aaaa", "bbbb"):
        demo_log(tmp_path, name, "outputs/latest/step.png")
    refused(build(batch, tmp_path, demo=[tmp_path / "demo"]), tmp_path, "sovrascritto")


def test_demo_session_enters_the_site(batch, tmp_path):
    render = tmp_path / "a.png"
    shutil.copyfile(batch / "verified" / "S01" / "t1_a0.png", render)
    demo_log(tmp_path, "aaaa", render.as_posix())
    count, check = build(batch, tmp_path, demo=[tmp_path / "demo"])
    assert count == 61 and not check.errors


def test_missing_files_are_refused(batch, tmp_path):
    demo_log(tmp_path, "aaaa", "outputs/mai_creato.png")
    refused(build(batch, tmp_path, demo=[tmp_path / "demo"]), tmp_path, "outputs/mai_creato.png")


def test_log_written_by_main_on_windows_is_readable(batch, tmp_path):
    render = tmp_path / "a.png"
    shutil.copyfile(batch / "verified" / "S01" / "t1_a0.png", render)
    path = demo_log(tmp_path, "aaaa", render.as_posix())
    text = path.read_text(encoding="utf-8").replace("sposta la lampada", "più in là")
    path.write_bytes(text.encode("cp1252"))
    count, _ = build(batch, tmp_path, demo=[path])
    assert count == 61
    assert "più in là" in (tmp_path / "out" / "data" / "sessions.js").read_text(encoding="utf-8")
