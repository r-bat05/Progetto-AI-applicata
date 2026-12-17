import json

from src.contracts import SceneGraph, SceneObject, SpatialRelation, VLMFeedback
from src.voice_agent import api
from src.voice_agent.benchmark import SUITE, _match, make_graph
from src.voice_agent.planner import (Session, build_plan, check_actions, extract_json,
                                     fix_action, plan_command)
from src.voice_agent.prompts import LIGHTING_PRESETS, SYSTEM_PROMPT

GRAPH = make_graph()          # desk_01 + lamp_01 (on_top_of desk_01)


def J(*actions, t="x"):
    return json.dumps({"transcript": t, "actions": list(actions)})


LEFT = {"op": "move_relative", "object_id": "lamp_01",
        "relations": [{"relation": "left_of", "target_id": "desk_01"}]}


def fake(*responses):
    calls = []

    def llm(messages):
        calls.append(messages)
        return responses[min(len(calls) - 1, len(responses) - 1)]
    llm.calls = calls
    return llm


def test_vocabulary_comes_from_contract():
    assert "evening_warm" in LIGHTING_PRESETS and "walnut_wood" in SYSTEM_PROMPT
    assert "animate_camera" in SYSTEM_PROMPT and "{" + "lights}" not in SYSTEM_PROMPT


def test_extract_json_strips_think_and_fences():
    raw = "<think>ragiono...</think>\n```json\n" + J(LEFT) + "\n```"
    assert extract_json(raw)["actions"][0]["op"] == "move_relative"


def test_fix_legacy_flat_relation_and_missing_target_and_nulls():
    objs = {o.id: o for o in GRAPH.objects}
    d = fix_action({"op": "move_relative", "object_id": "lamp_01", "relation": "left_of",
                    "description": None, "boh": 1}, set(objs), objs)
    assert d["relations"] == [{"relation": "left_of", "target_id": "desk_01"}]
    assert "boh" not in d and "description" not in d


def test_add_object_id_generated_and_deduped():
    acts, errs = check_actions([{"op": "add_object", "object_id": "lamp_01", "description": "desk lamp"},
                                {"op": "add_object", "description": "wooden chair"}], GRAPH)
    assert errs == [] and [a.object_id for a in acts] == ["lamp_02", "chair_01"]


def test_errors_are_reported_with_original_index():
    acts, errs = check_actions([
        LEFT,
        {"op": "remove_object", "object_id": "ghost"},
        {"op": "set_material", "object_id": "desk_01"},          # manca material_preset (contratto)
        {"op": "set_camera"},                                    # vuota (semantica)
        {"op": "transform_object", "object_id": "lamp_01"},      # nessun delta
        {"op": "set_light", "lighting_preset": "disco"},         # preset inesistente
    ], GRAPH)
    assert len(acts) == 1
    assert [e.split(" ")[1] for e in errs] == ["1", "2", "3", "4", "5"]


def test_new_object_usable_as_target_in_same_plan():
    acts, errs = check_actions([
        {"op": "add_object", "object_id": "chair_01", "description": "chair"},
        {"op": "move_relative", "object_id": "lamp_01",
         "relations": [{"relation": "next_to", "target_id": "chair_01"}]}], GRAPH)
    assert errs == [] and len(acts) == 2


def test_removed_object_cannot_be_target():
    _, errs = check_actions([{"op": "remove_object", "object_id": "desk_01"},
                             {"op": "move_relative", "object_id": "lamp_01",
                              "relations": [{"relation": "next_to", "target_id": "desk_01"}]}], GRAPH)
    assert len(errs) == 1


def test_build_plan_keeps_valid_actions_when_some_fail():
    plan, errs = build_plan(J(LEFT, {"op": "remove_object", "object_id": "ghost"}), GRAPH)
    assert len(plan.actions) == 1 and len(errs) == 1


def test_retry_with_errors_then_success():
    bad = J({"op": "move_relative", "object_id": "lampada",
             "relations": [{"relation": "left_of", "target_id": "desk_01"}]})
    llm = fake(bad, J(LEFT))
    plan = plan_command(GRAPH, "sposta la lampada a sinistra", llm=llm)
    assert len(llm.calls) == 2 and plan.actions[0].object_id == "lamp_01"
    assert "lampada" in llm.calls[1][-1]["content"]          # gli errori tornano all'LLM


def test_garbage_json_retries_then_empty_plan():
    plan = plan_command(GRAPH, "boh", llm=fake("non è json"), max_retries=1)
    assert plan.actions == []


def test_partial_plan_kept_after_retries():
    plan = plan_command(GRAPH, "x", llm=fake(J(LEFT, {"op": "remove_object", "object_id": "ghost"})),
                        max_retries=1)
    assert [a.op for a in plan.actions] == ["move_relative"]


def test_empty_actions_is_valid_for_non_commands():
    llm = fake(J())
    assert plan_command(GRAPH, "che ore sono?", llm=llm).actions == [] and len(llm.calls) == 1


def test_feedback_and_history_in_prompt():
    llm = fake(J(LEFT))
    s = Session()
    s.add("aggiungi una lampada", build_plan(J(LEFT), GRAPH)[0])
    fb = VLMFeedback(is_valid=False, failed_relations=["lamp_01 on_top_of desk_01"], fix_suggestion="alzala")
    plan_command(GRAPH, "metti la lampada sopra la scrivania", fb, s, llm=llm)
    user = llm.calls[0][1]["content"]
    assert "ERRORE DAL VERIFICATORE" in user and "CRONOLOGIA" in user and "alzala" in user
    assert "move_relative lamp_01 left_of:desk_01" in user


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


def test_benchmark_expectations_are_consistent():
    """Un piano 'ideale' scritto a mano deve soddisfare le attese (verifica il matcher)."""
    ideal = {"sposta la lampada a sinistra": LEFT}
    cmd, expects = SUITE[0]
    assert all(_match(ideal[cmd] | {"relations": ideal[cmd]["relations"]}, e) for e in expects)
    assert not _match({"op": "set_camera", "camera_height_delta": 0.5}, {"op": "set_camera", "camera_height_delta_sign": -1})
