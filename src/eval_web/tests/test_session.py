import pytest

from src.contracts import Action, RunLog, SceneActionPlan, SceneGraph, SceneObject, VLMFeedback
from src.eval_web.benchmark.runner import Pipeline
from src.eval_web.fixtures.mock_data import write_glb, write_png
from src.eval_web.paths import REPO_ROOT
from src.eval_web.session import Recorder, record_session
from src.eval_web.site.build_site import build_site
from src.eval_web.site.deliverable import Check, check_files, demo_sessions
from src.eval_web.vlm.judge import SKIPPED_PREFIX


def fake_pipeline(resets=None, verdict=VLMFeedback(is_valid=True)):
    """Aggiunge un oggetto per comando; "rompi" fa fallire il render."""
    seen = []

    def plan(command, graph, feedback=None):
        seen.append(command)
        return SceneActionPlan(transcript=command, actions=[
            Action(op="add_object", object_id=f"o{len(graph.objects) + 1}_01", description=command)])

    def apply(graph, plan_, resolver):
        g = graph.model_copy(deep=True)
        a = plan_.actions[0]
        g.objects.append(SceneObject(id=a.object_id, description=a.description, bbox_size=(1, 1, 1)))
        return g

    def render(graph, out_dir, tag):
        if graph.objects[-1].description == "rompi":
            raise RuntimeError("Blender non risponde")
        out_dir.mkdir(parents=True, exist_ok=True)
        png, glb = out_dir / f"{tag}.png", out_dir / f"{tag}.glb"
        write_png(png, graph)
        write_glb(glb, graph)
        return graph, png, glb

    pipeline = Pipeline("real", plan, apply, render, lambda d: None, lambda *a: verdict,
                        reset_scene=(resets if resets is not None else []).append)
    return pipeline, seen


def recorder(tmp_path, pipeline, **kwargs):
    kwargs.setdefault("progress", lambda _: None)
    return Recorder(pipeline, tmp_path / "sessions", "demo1", **kwargs)


def rows(rec):
    return [RunLog.model_validate_json(x) for x in rec.log_path.read_text(encoding="utf-8").splitlines()]


def test_text_and_voice_turns_build_one_session(tmp_path):
    wav = tmp_path / "comando.wav"
    wav.write_bytes(b"RIFF finto")
    resets = []
    pipeline, seen = fake_pipeline(resets)
    rec = recorder(tmp_path, pipeline, transcribe=lambda path: "  una lampada ")
    assert record_session(rec, ["una scrivania", str(wav)], progress=lambda _: None) == 0
    first, second = rows(rec)
    assert resets == ["demo1"] and seen == ["una scrivania", "una lampada"]
    assert (first.turn, second.turn) == (1, 2) and first.run_id == second.run_id == "demo1"
    assert first.audio_path is None and (REPO_ROOT / second.audio_path).read_bytes() == b"RIFF finto"
    assert second.user_command == "una lampada" and second.graph_before == first.graph_after
    assert first.render_path != second.render_path

    check = Check()
    assert demo_sessions([rec.folder], check) == {"demo1"}
    check_files([rec.folder], check)
    assert check.errors == []
    assert build_site([rec.folder], tmp_path / "site") == 1
    assert len(list((tmp_path / "site" / "assets").glob("*.wav"))) == 1


@pytest.mark.parametrize("command, verdict", [
    ("rompi", VLMFeedback(is_valid=True)),
    ("sedia", VLMFeedback(is_valid=True, fix_suggestion=f"{SKIPPED_PREFIX}: spento")),
])
def test_failed_turn_is_not_saved(tmp_path, command, verdict):
    pipeline, _ = fake_pipeline(verdict=verdict)
    rec = recorder(tmp_path, pipeline)
    assert record_session(rec, [command, "mai eseguito"], progress=lambda _: None) == 2
    assert rec.turns == 0 and not rec.log_path.exists() and rec.graph == SceneGraph(scene_id="demo1")
    assert not (rec.folder / "turn.jsonl").exists()


def test_interactive_mode_goes_on_after_errors(tmp_path):
    pipeline, seen = fake_pipeline()
    rec = recorder(tmp_path, pipeline, transcribe=lambda path: "tazza")
    answers = iter(["rompi", "manca.wav", "", "libro", "fine"])

    def record(path, seconds):
        path.write_bytes(b"RIFF")
        return path

    assert record_session(rec, [], 3, ask=lambda _: next(answers), record=record,
                          progress=lambda _: None) == 0
    assert seen == ["rompi", "tazza", "libro"] and rec.turns == 2
    assert [r.turn for r in rows(rec)] == [1, 2]
    assert sorted(p.name for p in (rec.folder / "audio").iterdir()) == ["t1.wav"]


def test_name_is_checked_and_never_overwritten(tmp_path):
    pipeline, _ = fake_pipeline()
    with pytest.raises(ValueError, match="solo lettere"):
        Recorder(pipeline, tmp_path, "../fuori")
    recorder(tmp_path, pipeline).run("una scrivania")
    with pytest.raises(ValueError, match="esiste gia'"):
        recorder(tmp_path, pipeline)
