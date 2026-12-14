import json
from pathlib import Path

import pytest

from src.contracts import SceneGraph, VLMFeedback
from src.voice_agent import api
from src.voice_agent.planner import (Session, normalize_plan, parse_plan, plan_command,
                                     validate_plan)

GRAPH = SceneGraph.model_validate_json(Path("mocks/sample_scene_graph.json").read_text())


def J(*actions, t="x"):
    return json.dumps({"transcript": t, "actions": list(actions)})


LEFT = {"op": "move_relative", "object_id": "lamp_01", "relation": "left_of", "target_id": "desk_01"}


def fake(*responses):
    calls = []

    def llm(messages):
        calls.append(messages)
        return responses[min(len(calls) - 1, len(responses) - 1)]
    llm.calls = calls
    return llm


def test_parse_strips_think_and_fences():
    raw = "<think>ragiono...</think>\n```json\n" + J(LEFT) + "\n```"
    assert parse_plan(raw).actions[0].relation == "left_of"


def test_normalize_fills_target_from_existing_relation():
    plan = parse_plan(J({"op": "move_relative", "object_id": "lamp_01", "relation": "left_of"}))
    assert normalize_plan(plan, GRAPH).actions[0].target_id == "desk_01"


def test_normalize_dedups_and_generates_ids():
    plan = parse_plan(J({"op": "add_object", "object_id": "lamp_01", "description": "desk lamp"},
                        {"op": "add_object", "description": "wooden chair"}))
    ids = [a.object_id for a in normalize_plan(plan, GRAPH).actions]
    assert ids == ["lamp_02", "chair_01"]


def test_validate_flags_unknown_ids_and_bad_values():
    plan = parse_plan(J({"op": "remove_object", "object_id": "ghost"},
                        {"op": "set_light", "lighting_preset": "disco"},
                        {"op": "set_camera"}))
    assert len(validate_plan(plan, GRAPH)) == 3


def test_new_object_usable_as_target_in_same_plan():
    plan = parse_plan(J({"op": "add_object", "object_id": "chair_01", "description": "chair"},
                        {"op": "move_relative", "object_id": "lamp_01", "relation": "next_to",
                         "target_id": "chair_01"}))
    assert validate_plan(plan, GRAPH) == []


def test_retry_with_errors_then_success():
    bad = J({"op": "move_relative", "object_id": "lampada", "relation": "left_of", "target_id": "desk_01"})
    llm = fake(bad, J(LEFT))
    plan = plan_command(GRAPH, "sposta la lampada a sinistra", llm=llm)
    assert len(llm.calls) == 2 and plan.actions[0].object_id == "lamp_01"
    assert "lampada" in llm.calls[1][-1]["content"]          # gli errori tornano all'LLM


def test_garbage_json_retries_then_empty_plan():
    plan = plan_command(GRAPH, "boh", llm=fake("non è json"), max_retries=1)
    assert plan.actions == []


def test_invalid_actions_dropped_after_retries():
    bad = {"op": "remove_object", "object_id": "ghost"}
    plan = plan_command(GRAPH, "x", llm=fake(J(LEFT, bad)), max_retries=1)
    assert [a.op for a in plan.actions] == ["move_relative"]


def test_feedback_and_history_in_prompt():
    llm = fake(J(LEFT))
    s = Session()
    s.add("aggiungi una lampada", parse_plan(J(LEFT)))
    fb = VLMFeedback(is_valid=False, failed_relations=["lamp_01 on_top_of desk_01"], fix_suggestion="alzala")
    plan_command(GRAPH, "metti la lampada sopra la scrivania", fb, s, llm=llm)
    user = llm.calls[0][1]["content"]
    assert "ERRORE DAL VERIFICATORE" in user and "CRONOLOGIA" in user and "alzala" in user


def test_api_text_and_session(monkeypatch):
    seen = []

    def llm(messages):
        seen.append(messages[1]["content"])
        return J(LEFT)
    monkeypatch.setattr("src.voice_agent.planner._ollama_json", llm)
    api.reset_session()
    p = api.plan_from_voice("sposta la lampada a sinistra", GRAPH)
    assert p.transcript == "sposta la lampada a sinistra"
    api.plan_from_voice("ancora un po'", GRAPH)
    assert "CRONOLOGIA" in seen[1] and "CRONOLOGIA" not in seen[0]
    api.plan_from_voice("ancora un po'", GRAPH, VLMFeedback(is_valid=False))  # retry VLM: sostituisce
    assert len(api._sessions[GRAPH.scene_id].turns) == 2
