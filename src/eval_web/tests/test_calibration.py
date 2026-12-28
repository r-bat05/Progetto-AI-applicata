import re

import pytest

from src.eval_web.vlm.calibration import CALIBRATION_DIR, CalibrationSet, run_calibration

from .helpers import holds, judgement

PATH = CALIBRATION_DIR / "calibration.json"
CASES = CalibrationSet.model_validate_json(PATH.read_text(encoding="utf-8")).cases


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.case_id)
def test_truth_is_consistent_with_positions(case):
    assert (CALIBRATION_DIR / case.image).is_file()
    objects = {o.id: o for o in case.graph.objects}
    for r in case.truth.relations:
        a, b = objects[r.subject], objects[r.target]
        if r.subject not in case.truth.missing_ids:
            assert holds(r.relation, a.position, a.bbox_size, b.position, b.bbox_size) is r.holds


def oracle(messages, temperature):
    """Finto VLM perfetto: i casi arrivano in ordine e risponde con la verita'."""
    case = _QUEUE.pop(0)
    by_label = {f"{r.subject} {r.relation} {r.target}": r.holds for r in case.truth.relations}
    text = messages[1]["content"][1]["text"]
    verdicts = {}
    index = 0
    for o in case.graph.objects:
        for rel in o.spatial_relations:
            index += 1
            assert re.search(rf"- R{index}: ", text)
            verdicts[f"R{index}"] = "yes" if by_label[f"{o.id} {rel.relation} {rel.target_id}"] else "no"
    return judgement({i: "not_visible" for i in case.truth.missing_ids}, verdicts, case.truth.missing_names)


_QUEUE: list = []


def test_perfect_judge_scores_100():
    _QUEUE[:] = list(CASES)
    report = run_calibration(PATH, chat=oracle)
    assert report["n_evaluated"] == len(CASES)
    for key in ("relations", "scene_validity"):
        assert report[key]["precision"] == report[key]["recall"] == 1.0
    assert report["missing_objects"] == {"expected": 2, "found": 2, "false_alarms": 0}


def test_yes_man_has_zero_recall():
    report = run_calibration(PATH, chat=lambda m, t: judgement())
    assert report["relations"]["recall"] == 0.0 and report["relations"]["precision"] is None
    assert report["missing_objects"]["found"] == 0


def test_unreachable_model_is_not_counted():
    report = run_calibration(PATH, chat=lambda m, t: (_ for _ in ()).throw(ConnectionError("down")))
    assert report["n_evaluated"] == 0 and report["relations"]["accuracy"] is None
