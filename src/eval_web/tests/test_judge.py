import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from openai import OpenAI

import src.llm_client
from src.contracts import SceneGraph, SceneObject, SpatialRelation, VLMFeedback
from src.eval_web import api
from src.eval_web.vlm import judge
from src.interfaces import Verifier

from .helpers import judgement

PNG = Path(__file__).parents[1] / "fixtures" / "calibration" / "c01.png"


def _obj(oid, description, *relations):
    return SceneObject(id=oid, description=description,
                       spatial_relations=[SpatialRelation(relation=r, target_id=t) for r, t in relations])


@pytest.fixture
def graph():
    return SceneGraph(scene_id="s", objects=[
        _obj("desk_01", "wooden desk"),
        _obj("books_01", "stack of books", ("on_top_of", "desk_01")),
        _obj("lamp_01", "brass lamp", ("on_top_of", "desk_01"), ("right_of", "books_01")),
    ])


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr(judge.time, "sleep", lambda _: None)
    monkeypatch.delenv("VLM_UNCLEAR_POLICY", raising=False)
    monkeypatch.delenv("VLM_REASONING_EFFORT", raising=False)


def run(graph, raw, prompt="una scrivania con sopra libri e una lampada"):
    return judge.evaluate_render(PNG, prompt, graph, chat=lambda m, t: raw)


def test_all_good(graph):
    out = run(graph, judgement(relations={"R1": "yes", "R2": "yes", "R3": "yes"}))
    assert out.status == "ok" and out.feedback == VLMFeedback(is_valid=True)


def test_failed_relation_keeps_all_relations_in_the_fix(graph):
    fb = run(graph, judgement(relations={"R1": "yes", "R2": "yes", "R3": "no"})).feedback
    assert fb.failed_relations == ["lamp_01 right_of books_01"] and not fb.is_valid
    # move_relative sostituisce le relazioni: la correzione non deve far cadere on_top_of
    assert "[on_top_of desk_01, right_of books_01]" in fb.fix_suggestion


def test_hidden_object_is_missing_and_its_relations_are_not_repeated(graph):
    fb = run(graph, judgement({"books_01": "not_visible"}, {"R1": "no", "R3": "no"})).feedback
    assert fb.missing_objects == ["books_01"] and fb.failed_relations == []
    assert "Do not add it again" in fb.fix_suggestion


@pytest.mark.parametrize("policy, valid", [("pass", True), ("fail", False)])
def test_unclear_policy(graph, monkeypatch, policy, valid):
    monkeypatch.setenv("VLM_UNCLEAR_POLICY", policy)
    assert run(graph, judgement(relations={"R1": "unclear"})).feedback.is_valid is valid


def test_extra_objects_are_filtered(graph):
    raw = judgement(extra=["lamps", "Office Chair", "camera", "walls", "lens", "desk lamp", "chair", "chair"])
    assert run(graph, raw).feedback.missing_objects == ["office chair", "chair"]


def test_removal_command_never_asks_to_add_back(graph):
    assert run(graph, judgement(extra=["chair"]), prompt="Togli la sedia").feedback.is_valid


def test_audio_path_is_not_sent_as_request(graph):
    seen = {}

    def chat(messages, temperature):
        seen["text"] = messages[1]["content"][1]["text"]
        return judgement()

    judge.evaluate_render(PNG, "runs/comando.wav", graph, chat=chat)
    assert "comando.wav" not in seen["text"] and "(not available)" in seen["text"]


def test_tolerates_think_blocks_fences_and_case(graph):
    raw = "<think>{x}</think>\n```json\n" + judgement(relations={"r3": "No"}) + "\n```"
    assert run(graph, raw).feedback.failed_relations == ["lamp_01 right_of books_01"]


def test_long_suggestion_is_capped(graph):
    fb = run(graph, judgement({o.id: "not_visible" for o in graph.objects})).feedback
    assert 0 < len(fb.fix_suggestion) <= judge.MAX_FIX_CHARS


def test_retries_with_rising_temperature_then_succeeds(graph):
    temperatures = []

    def chat(messages, temperature):
        temperatures.append(temperature)
        return "not json" if len(temperatures) < 3 else judgement()

    assert judge.evaluate_render(PNG, "x", graph, chat=chat).status == "ok"
    assert temperatures == [0.0, 0.2, 0.4]


class _Busy(Exception):
    status_code = 429


def test_rate_limit_is_retried_without_raising_temperature(graph):
    temperatures = []

    def chat(messages, temperature):
        temperatures.append(temperature)
        if len(temperatures) < 5:
            raise _Busy()
        return judgement()

    assert judge.evaluate_render(PNG, "x", graph, chat=chat).status == "ok"
    assert temperatures == [0.0] * 5


def test_persistent_rate_limit_gives_up(graph):
    calls = []

    def chat(messages, temperature):
        calls.append(1)
        raise _Busy()

    assert judge.evaluate_render(PNG, "x", graph, chat=chat).status == "unavailable"
    assert len(calls) == len(judge.RETRY_WAITS_S) + 1


def test_fail_open_is_declared(graph, tmp_path):
    for out in (run(graph, "garbage"), judge.evaluate_render(tmp_path / "no.png", "x", graph)):
        assert out.status == "unavailable" and out.feedback.is_valid
        assert out.feedback.fix_suggestion.startswith(judge.SKIPPED_PREFIX)


def test_signature_matches_the_interface():
    import inspect
    official = list(inspect.signature(Verifier.verify_render).parameters)[1:]
    assert list(inspect.signature(api.verify_render).parameters) == official


# ---------------------------------------------------------------- trasporto HTTP (server finto)
class _FakeOpenAI(BaseHTTPRequestHandler):
    requests: list = []
    mode = "ok"

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).requests.append(body)
        if self.mode == "no_model":
            return self._send(404, {"error": {"message": "model not found"}})
        if self.mode == "no_reasoning" and "reasoning_effort" in body:
            return self._send(400, {"error": {"message": "unknown field reasoning_effort"}})
        self._send(200, {"id": "x", "object": "chat.completion", "created": 0, "model": "m", "choices": [
            {"index": 0, "finish_reason": "stop",
             "message": {"role": "assistant", "content": judgement(relations={"R1": "no"})}}]})

    def _send(self, code, payload):
        data = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def server(monkeypatch):
    _FakeOpenAI.requests, _FakeOpenAI.mode = [], "ok"
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _FakeOpenAI)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    monkeypatch.setattr(src.llm_client, "client",
                        OpenAI(base_url=f"http://127.0.0.1:{httpd.server_port}/v1", api_key="x"))
    monkeypatch.setenv("VLM_MODEL", "modello-vlm")
    yield _FakeOpenAI
    httpd.shutdown()


def test_request_format(graph, server):
    fb = api.verify_render(PNG, "x", graph)
    assert fb.failed_relations == ["books_01 on_top_of desk_01"]
    body = server.requests[0]
    assert body["model"] == "modello-vlm" and body["reasoning_effort"] == "none"
    assert body["response_format"]["json_schema"]["name"] == "VLMJudgement"
    assert body["messages"][1]["content"][0]["image_url"]["url"].startswith("data:image/png;base64,")


def test_provider_without_reasoning_effort(graph, server):
    server.mode = "no_reasoning"
    assert not api.verify_render(PNG, "x", graph).is_valid
    assert "reasoning_effort" not in server.requests[-1] and len(server.requests) == 2


def test_missing_model_is_not_retried(graph, server):
    server.mode = "no_model"
    assert api.verify_render(PNG, "x", graph).fix_suggestion.startswith(judge.SKIPPED_PREFIX)
    assert len(server.requests) == 1


def test_server_down_does_not_crash(graph, monkeypatch):
    monkeypatch.setattr(src.llm_client, "client", OpenAI(base_url="http://127.0.0.1:1/v1", api_key="x"))
    fb = api.verify_render(PNG, "x", graph)
    assert fb.is_valid and fb.fix_suggestion.startswith(judge.SKIPPED_PREFIX)
