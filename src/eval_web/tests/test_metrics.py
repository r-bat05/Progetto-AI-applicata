import json
import shutil

import pytest

from src.contracts import VLMFeedback
from src.eval_web.__main__ import main
from src.eval_web.benchmark.metrics import (build_report, evaluate_run, load_batch, mcnemar_exact,
                                            read_log)
from src.eval_web.benchmark.schema import load_dataset
from src.eval_web.fixtures.mock_data import generate

SCENES = {s.scene_id: s for s in load_dataset().scenes}


@pytest.fixture(scope="module")
def batch(tmp_path_factory):
    return generate(tmp_path_factory.mktemp("runs"))


@pytest.fixture(scope="module")
def report(batch):
    return build_report(batch)


def logs(batch, mode, scene_id):
    runs = read_log(batch / mode / scene_id / "log.jsonl", mode)
    return next(iter(runs.values()))


def test_known_numbers_of_the_mock_batch(report):
    """Valori ricavati a mano dagli errori iniettati in fixtures/mock_data.py."""
    base, ver = report["summary"]["baseline"], report["summary"]["verified"]
    assert (base["relations"]["satisfied"], base["relations"]["expected"]) == (75, 87)
    assert (ver["relations"]["satisfied"], ver["relations"]["expected"]) == (83, 87)
    assert base["scene_success"] == pytest.approx(21 / 30)
    assert ver["scene_success"] == pytest.approx(27 / 30)
    assert base["attempts_histogram"] == {"1": 47}
    assert ver["attempts_histogram"] == {"1": 37, "2": 8, "3": 2}
    assert (base["vlm_calls"], ver["vlm_calls"], ver["vlm_skipped"]) == (0, 59, 0)
    assert report["rsr_per_repeat"] == {"1": {"baseline": 75 / 87, "verified": 83 / 87}}


def test_paired_comparison(report):
    paired = report["paired"]
    assert paired["recovered"] == ["S04", "S09", "S12", "S17", "S20", "S22", "S26"]
    assert paired["worsened"] == ["S07"]
    assert paired["both_failed"] == ["S15", "S28"]
    assert len(paired["both_ok"]) == 20 and paired["unpaired"] == []
    assert paired["mcnemar_p"] == pytest.approx(18 / 256)


def test_vlm_detection_matrix(report):
    d = report["vlm_detection"]
    assert (d["tp"], d["fp"], d["fn"], d["tn"]) == (14, 1, 0, 44)


@pytest.mark.parametrize("b, c, p", [(0, 0, 1.0), (7, 1, 18 / 256), (1, 7, 18 / 256),
                                     (5, 0, 0.0625), (3, 3, 1.0)])
def test_mcnemar(b, c, p):
    assert mcnemar_exact(b, c) == pytest.approx(p)


def test_incomplete_run_counts_as_failed(batch):
    rows = logs(batch, "baseline", "S21")          # 3 turni
    run = evaluate_run(SCENES["S21"], rows[:2], "baseline")
    assert not run.completed and not run.success
    assert {r.status for r in run.final.relations} == {"missing_object"}
    assert len(run.final.relations) == len(SCENES["S21"].final.relations)

    crashed = evaluate_run(SCENES["S21"], rows, "baseline", completed=False)
    assert not crashed.success and len(crashed.turns) == 3

def test_failed_final_render_is_incomplete(batch):
    rows = logs(batch, "baseline", "S21")
    rows[-1] = rows[-1].model_copy(update={"graph_after": None})
    run = evaluate_run(SCENES["S21"], rows, "baseline")
    assert not run.completed and not run.success

def test_skipped_verification_is_reported(batch):
    rows = logs(batch, "verified", "S01")
    skipped = [rows[0].model_copy(update={"vlm_feedback": VLMFeedback(
        is_valid=True, fix_suggestion="VERIFICATION_SKIPPED: timeout")})]
    run = evaluate_run(SCENES["S01"], skipped, "verified")
    assert (run.vlm_calls, run.vlm_skipped, sum(run.vlm_matrix)) == (0, 1, 0)


def _copy(batch, tmp_path):
    shutil.copytree(batch, tmp_path / "b")
    return tmp_path / "b"


def test_empty_scene_folder_is_a_failed_run(batch, tmp_path):
    copy = _copy(batch, tmp_path)
    (copy / "baseline" / "S01" / "log.jsonl").unlink()
    run = next(r for r in load_batch(copy) if r.scene_id == "S01" and r.mode == "baseline")
    assert not run.completed and run.final.relations[0].status == "missing_object"


def test_last_execution_wins_and_repeats_are_separated(batch, tmp_path):
    path = _copy(batch, tmp_path) / "baseline" / "S09" / "log.jsonl"
    original = path.read_text(encoding="utf-8")
    path.write_text(original + original + original.replace("S09-base-r1", "S09-base-r2"),
                    encoding="utf-8")
    runs = read_log(path, "baseline")
    assert {k: len(v) for k, v in runs.items()} == {"S09-base-r1": 1, "S09-base-r2": 1}
    repeats = [r.repeat for r in load_batch(path.parents[2]) if r.scene_id == "S09"]
    assert sorted(repeats) == [1, 1, 2]            # baseline r1 e r2, verified r1


def test_corrupted_logs_are_rejected(batch, tmp_path):
    copy = _copy(batch, tmp_path)
    with pytest.raises(ValueError, match="non coerente"):
        read_log(copy / "verified" / "S01" / "log.jsonl", "baseline")
    path = copy / "baseline" / "S01" / "log.jsonl"
    path.write_text(path.read_text(encoding="utf-8") + '{"run_id": "tronc', encoding="utf-8")
    with pytest.raises(ValueError, match="riga 2"):
        load_batch(copy)


def test_cli(batch, tmp_path, capsys):
    out = tmp_path / "results.json"
    assert main(["bench", "eval", str(batch), "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "DATI DI PROVA" in text and "86.2% (75/87)" in text and "95.4% (83/87)" in text
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert len(saved["runs"]) == 60 and saved["tolerances"]["next_to_m"] == 0.6
    text.encode("cp1252")                          # console di Windows con output rediretto

    assert main(["bench", "eval", str(batch), "--scene", "s09"]) == 0
    detail = capsys.readouterr().out
    assert "books on_top_of desk" in detail and "[NO]" in detail
    detail.encode("cp1252")

    assert main(["bench", "eval", str(batch), "--scene", "S99"]) == 1
    assert main(["bench", "eval", str(tmp_path / "vuota")]) == 1
