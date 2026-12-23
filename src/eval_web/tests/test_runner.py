import dataclasses
import json
from pathlib import Path

import pytest

from src.contracts import VLMFeedback
from src.eval_web.__main__ import main
from src.eval_web.benchmark.batch_files import drop_run, read_status
from src.eval_web.benchmark.metrics import build_report, read_log
from src.eval_web.benchmark.mock_pipeline import mock_pipeline
from src.eval_web.benchmark.runner import (MAX_CONSECUTIVE_FAILURES, prepare_batch, run_batch,
                                           run_id_for, select_scenes)
from src.eval_web.benchmark.schema import load_dataset
from src.eval_web.vlm.judge import SKIPPED_PREFIX

QUIET = lambda _line: None  # noqa: E731


def run(tmp_path, pipeline=None, scenes=("S01",), name="b", **kwargs):
    batch = tmp_path / name
    kwargs.setdefault("progress", QUIET)
    result = run_batch(pipeline or mock_pipeline(), batch, select_scenes(list(scenes)), **kwargs)
    return batch, result


def rows(batch, mode, scene, repeat=1):
    runs = read_log(batch / mode / scene / "log.jsonl", mode)
    return runs.get(run_id_for(scene, mode, repeat), [])


def counting(pipeline, **names):
    """Copia della pipeline con le funzioni indicate avvolte da un contatore."""
    calls = {n: [] for n in names}
    wrapped = {}
    for name in names:
        inner = getattr(pipeline, name)
        def fn(*args, _inner=inner, _name=name, **kw):
            calls[_name].append(args)
            return _inner(*args, **kw)
        wrapped[name] = fn
    return dataclasses.replace(pipeline, **wrapped), calls


def test_commands_are_unique_per_scene():
    # la pipeline finta riconosce il turno dal testo del comando
    for scene in load_dataset().scenes:
        commands = [t.command for t in scene.turns]
        assert len(commands) == len(set(commands)), scene.scene_id


@pytest.fixture(scope="module")
def full(tmp_path_factory):
    batch, result = run(tmp_path_factory.mktemp("full"), scenes=(), name="full")
    return batch, result


def test_full_mock_batch(full):
    batch, result = full
    assert (result.done, result.failed, result.aborted) == (60, 0, False)
    report = build_report(batch)
    assert report["batch"]["mode"] == "mock"
    summary = report["summary"]
    assert summary["baseline"]["incomplete"] == summary["verified"]["incomplete"] == 0
    assert summary["verified"]["relations"]["satisfied"] > summary["baseline"]["relations"]["satisfied"]
    paired = report["paired"]
    assert paired["recovered"] == ["S04", "S09", "S12", "S17", "S20", "S22", "S26"]
    assert paired["worsened"] == ["S07"]
    assert paired["both_failed"] == ["S15", "S28"]


def test_logs_are_valid_and_paths_relative(full):
    batch, _ = full
    for mode in ("baseline", "verified"):
        for log in sorted((batch / mode).glob("*/log.jsonl")):
            for runs in read_log(log, mode).values():
                for row in runs:
                    for path in (row.render_path, row.glb_path):
                        assert path and "\\" not in path and not Path(path).is_absolute()
                    assert (row.graph_after is not None) and row.graph_before is not None
                    assert (row.vlm_feedback is not None) == (mode == "verified")


def test_baseline_never_verifies_and_makes_one_attempt_per_turn(tmp_path):
    pipeline, calls = counting(mock_pipeline(), verify_render=1)
    batch, _ = run(tmp_path, pipeline, scenes=("S21",), modes=("baseline",))
    assert calls["verify_render"] == []
    assert [(r.turn, r.attempt) for r in rows(batch, "baseline", "S21")] == [(1, 0), (2, 0), (3, 0)]


def test_verified_corrects_and_stops_on_valid(tmp_path):
    batch, _ = run(tmp_path, scenes=("S04",), modes=("verified",))
    final = [r for r in rows(batch, "verified", "S04") if r.turn == 1]
    assert [r.attempt for r in final] == [0, 1]
    assert final[0].vlm_feedback.is_valid is False and final[1].vlm_feedback.is_valid is True
    assert final[1].graph_before == final[0].graph_after       # correzione sul grafo CORRENTE
    assert final[1].plan.actions and final[1].plan.actions[0].op == "move_relative"


def feedback_pipeline(make_feedback):
    """Pipeline in cui il VLM boccia sempre, con il feedback costruito da make_feedback(n)."""
    state = {"n": 0}
    base = mock_pipeline()

    def verify(png, command, graph):
        state["n"] += 1
        return make_feedback(state["n"])
    return dataclasses.replace(base, verify_render=verify), state


def test_identical_feedback_stops_the_loop(tmp_path):
    pipeline, _ = feedback_pipeline(lambda n: VLMFeedback(is_valid=False, failed_relations=["a on_top_of b"]))
    batch, _ = run(tmp_path, pipeline, scenes=("S01",), modes=("verified",), max_corrections=2)
    assert [r.attempt for r in rows(batch, "verified", "S01") if r.turn == 1] == [0, 1]


def test_changing_feedback_uses_all_corrections(tmp_path):
    pipeline, _ = feedback_pipeline(lambda n: VLMFeedback(is_valid=False, failed_relations=[f"a on_top_of b{n}"]))
    batch, _ = run(tmp_path, pipeline, scenes=("S01",), modes=("verified",), max_corrections=2)
    assert [r.attempt for r in rows(batch, "verified", "S01") if r.turn == 1] == [0, 1, 2]


def test_planner_receives_previous_feedback(tmp_path):
    pipeline, calls = counting(mock_pipeline(), plan_from_voice=3)
    run(tmp_path, pipeline, scenes=("S04",), modes=("verified",))
    first, second = calls["plan_from_voice"][-2:]           # turno finale: a0 e a1
    assert first[2] is None and second[2] is not None and second[2].is_valid is False


def test_session_reset_before_every_run(tmp_path):
    seen = []
    pipeline = dataclasses.replace(mock_pipeline(), reset_scene=seen.append)
    run(tmp_path, pipeline, scenes=("S01", "S02"), repeats=2)
    assert seen == ["S01"] * 4 + ["S02"] * 4


def test_render_failure_marks_run_failed_and_batch_continues(tmp_path):
    base = mock_pipeline()

    def render(graph, out, tag):
        if graph.scene_id == "S01":
            raise RuntimeError("blender morto")
        return base.render_scene(graph, out, tag)
    batch, result = run(tmp_path, dataclasses.replace(base, render_scene=render),
                        scenes=("S01", "S02"), modes=("baseline",))
    assert (result.done, result.failed, result.aborted) == (1, 1, False)
    status = read_status(batch / "baseline" / "status.jsonl")
    assert status["S01-base-r1"]["status"] == "failed" and "blender morto" in status["S01-base-r1"]["reason"]
    assert rows(batch, "baseline", "S01")[-1].graph_after is None
    report = build_report(batch)
    assert report["summary"]["baseline"]["incomplete"] == 1


def test_failure_in_last_correction_is_not_counted_as_complete(tmp_path):
    base = mock_pipeline()

    def render(graph, out, tag):
        if tag == "t1_a1":
            raise RuntimeError("crash")
        return base.render_scene(graph, out, tag)
    batch, result = run(tmp_path, dataclasses.replace(base, render_scene=render),
                        scenes=("S04",), modes=("verified",))
    assert result.failed == 1
    assert build_report(batch)["summary"]["verified"]["incomplete"] == 1


def test_batch_stops_after_consecutive_failures(tmp_path):
    def boom(*_args):
        raise RuntimeError("llm spento")
    batch, result = run(tmp_path, dataclasses.replace(mock_pipeline(), plan_from_voice=boom),
                        scenes=(), modes=("baseline",))
    assert result.aborted and result.failed == MAX_CONSECUTIVE_FAILURES and result.done == 0
    assert not (batch / "baseline" / "S04").exists()


def test_vlm_unavailable_marks_verified_run_failed(tmp_path):
    skipped = VLMFeedback(is_valid=True, fix_suggestion=f"{SKIPPED_PREFIX}: timeout")
    pipeline = dataclasses.replace(mock_pipeline(), verify_render=lambda *_a: skipped)
    batch, result = run(tmp_path, pipeline, scenes=("S01",))
    assert (result.done, result.failed) == (1, 1)               # baseline ok, verified fallita
    status = read_status(batch / "verified" / "status.jsonl")["S01-ver-r1"]
    assert status["status"] == "failed" and "VLM" in status["reason"]
    assert len(rows(batch, "verified", "S01")) == 1             # la riga e' stata comunque scritta
    # il log sembra completo (render riuscito) ma l'esito 'failed' lo rende incompleto
    assert rows(batch, "verified", "S01")[-1].graph_after is not None
    assert build_report(batch)["summary"]["verified"]["incomplete"] == 1


def test_resume_after_interruption_has_no_duplicates(tmp_path):
    base = mock_pipeline()
    state = {"s09": 0}

    def verify(png, command, graph):
        if graph.scene_id == "S09":
            state["s09"] += 1
            if state["s09"] == 2:                                # dopo il tentativo 0 di S09, in verified
                raise KeyboardInterrupt
        return base.verify_render(png, command, graph)
    interrupted = dataclasses.replace(base, verify_render=verify)
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, interrupted, scenes=("S01", "S09"))
    batch = tmp_path / "b"
    assert read_status(batch / "verified" / "status.jsonl").keys() == {"S01-ver-r1"}
    stale = batch / "verified" / "S09" / "r1" / "vecchio.png"
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_bytes(b"x")

    counted, calls = counting(base, plan_from_voice=3)
    _, result = run(tmp_path, counted, scenes=("S01", "S09"), resume=True)
    assert (result.done, result.skipped, result.failed) == (1, 3, 0)
    assert not stale.exists()
    for mode in ("baseline", "verified"):
        for scene in ("S01", "S09"):
            keys = [(r.turn, r.attempt) for r in rows(batch, mode, scene)]
            assert len(keys) == len(set(keys)) > 0
    lines = (batch / "verified" / "S09" / "log.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(rows(batch, "verified", "S09")) == 2      # a0 + a1, nessuna riga vecchia
    assert build_report(batch)["summary"]["verified"]["incomplete"] == 0
    # S01 era gia' completa in entrambe le modalita': non viene ripianificata
    assert not any(args[1].scene_id == "S01" for args in calls["plan_from_voice"])


def test_drop_run_removes_only_that_run_and_broken_lines(tmp_path):
    log = tmp_path / "log.jsonl"
    log.write_text('{"run_id": "A", "x": 1}\n{"run_id": "B", "x": 2}\n{"run_id": "A", "x"', encoding="utf-8")
    assert drop_run(log, "A") == 2
    assert [json.loads(l)["run_id"] for l in log.read_text(encoding="utf-8").splitlines()] == ["B"]


def test_prepare_batch_rules(tmp_path):
    pipeline = mock_pipeline()
    batch = tmp_path / "x"
    with pytest.raises(ValueError, match="non trovato"):
        prepare_batch(batch, pipeline, None, resume=True)
    assert prepare_batch(batch, pipeline, 1, resume=False) == 1
    with pytest.raises(ValueError, match="esiste gia"):
        prepare_batch(batch, pipeline, None, resume=False)
    assert prepare_batch(batch, pipeline, None, resume=True) == 1
    with pytest.raises(ValueError, match="diverso"):
        prepare_batch(batch, pipeline, 2, resume=True)
    other = tmp_path / "y"
    other.mkdir()
    (other / "file.txt").write_text("x")
    with pytest.raises(ValueError, match="non e' vuota"):
        prepare_batch(other, pipeline, None, resume=False)


def test_resume_refuses_changed_models(tmp_path):
    batch = tmp_path / "m"
    with_model = dataclasses.replace(mock_pipeline(), info={"vlm_model": "qwen"})
    prepare_batch(batch, with_model, None, resume=False)
    changed = dataclasses.replace(mock_pipeline(), info={"vlm_model": "llama"})
    with pytest.raises(ValueError, match="gli stessi modelli"):
        prepare_batch(batch, changed, None, resume=True)


def test_select_scenes_validates_ids():
    assert [s.scene_id for s in select_scenes(["S09", "S01"])] == ["S01", "S09"]
    with pytest.raises(ValueError, match="S99"):
        select_scenes(["S99"])


def test_cli_run_resume_and_eval(tmp_path, capsys):
    out = ["--out", str(tmp_path), "--batch-id", "cli"]
    assert main(["bench", "run", "--pipeline", "mock", "--scenes", "s01,S09", *out]) == 0
    assert main(["bench", "run", "--pipeline", "mock", "--scenes", "S01", *out]) == 1   # esiste gia'
    assert main(["bench", "run", "--pipeline", "mock", "--scenes", "S01,S09", "--resume", *out]) == 0
    assert "saltate 4" in capsys.readouterr().out
    assert main(["bench", "eval", str(tmp_path / "cli")]) == 0
    assert (tmp_path / ".gitignore").exists()
    with pytest.raises(SystemExit):
        main(["bench", "run", "--pipeline", "mock", "--resume"])                      # manca --batch-id
