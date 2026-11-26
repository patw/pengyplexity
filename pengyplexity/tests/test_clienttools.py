"""Tests for client tools: tools an API client runs itself mid-turn.

The round trip is tested over real HTTP (a threaded werkzeug server), because
the whole point is two requests on two server threads meeting in the middle:
the turn's SSE stream announces the call, and a separate request answers it.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from werkzeug.serving import make_server

from pengyplexity.app import create_app, get_state
from pengyplexity.config import Config
from pengyplexity.core.agent import Agent
from pengyplexity.core.auth import create_admin
from pengyplexity.core.cancel import CancelToken
from pengyplexity.core.clienttools import (
    MAX_CLIENT_TOOLS,
    ClientToolSession,
    InvalidClientTools,
    PendingCalls,
    parse_client_tools,
)
from pengyplexity.core.modelclient import ChatResponse, ModelClient, ToolCall
from pengyplexity.core.streaming import collect_events
from pengyplexity.core.toolexec import BUILTIN_TOOL_NAMES

LOOKUP = {
    "name": "lookup",
    "description": "Look something up on the client.",
    "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
}


class ToolThenEchoModel(ModelClient):
    """Calls the first client tool it is offered, then answers with whatever
    that tool returned — so the answer proves the result reached the model."""

    def __init__(self, tool="lookup", arguments=None):
        self.tool = tool
        self.arguments = arguments or {"q": "deploy"}
        self.offered = []

    def chat(self, messages, tools=None, temperature=None):
        self.offered.append([t["function"]["name"] for t in tools or []])
        last = messages[-1]
        if last["role"] == "tool":
            return ChatResponse(content=f"Client said: {last['content']}")
        if tools and any(t["function"]["name"] == self.tool for t in tools):
            return ChatResponse(
                content="",
                tool_calls=[ToolCall(id="", name=self.tool, arguments=self.arguments)],
            )
        return ChatResponse(content="No tool offered.")


def _agent(model):
    executed = []

    def executor(name, args, workspace):
        executed.append(name)
        return "server tool ran"

    agent = Agent(model=model, tool_executor=executor, workspace=Path("."), tools=[])
    return agent, executed


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_parse_accepts_both_shapes():
    bare = parse_client_tools([LOOKUP], BUILTIN_TOOL_NAMES)
    wrapped = parse_client_tools([{"type": "function", "function": LOOKUP}], BUILTIN_TOOL_NAMES)
    assert bare == wrapped
    assert bare[0] == {"type": "function", "function": LOOKUP}


def test_parse_defaults_missing_parameters():
    schemas = parse_client_tools([{"name": "ping"}], BUILTIN_TOOL_NAMES)
    assert schemas[0]["function"]["parameters"] == {"type": "object", "properties": {}}


@pytest.mark.parametrize("raw, message", [
    ({"name": "x"}, "must be a list"),
    ([{"name": "has space"}], "must be 1-64"),
    ([{"description": "nameless"}], "must be 1-64"),
    (["lookup"], "must be an object"),
    ([{"name": "read_file"}], "built-in tool"),
    ([LOOKUP, LOOKUP], "defined twice"),
    ([{"name": "x", "parameters": "nope"}], "JSON Schema"),
    ([{"name": "x", "description": 5}], "description"),
    ([{"name": f"t{i}"} for i in range(MAX_CLIENT_TOOLS + 1)], "at most"),
])
def test_parse_rejects(raw, message):
    with pytest.raises(InvalidClientTools, match=message):
        parse_client_tools(raw, BUILTIN_TOOL_NAMES)


def test_every_server_tool_name_is_reserved():
    for name in ("web_search", "run_bash", "make_chart", "save_memory"):
        assert name in BUILTIN_TOOL_NAMES


# ---------------------------------------------------------------------------
# PendingCalls / ClientToolSession
# ---------------------------------------------------------------------------


def test_resolve_wakes_the_waiter():
    pending = PendingCalls()
    call_id = pending.open("alice", "t1")
    got = []
    waiter = threading.Thread(
        target=lambda: got.append(pending.wait("alice", "t1", call_id, timeout=5))
    )
    waiter.start()
    assert pending.resolve("alice", "t1", call_id, "result!")
    waiter.join(timeout=5)
    assert got == ["result!"]
    assert len(pending) == 0


def test_resolve_before_wait_is_kept():
    # A fast client can answer before the turn starts waiting.
    pending = PendingCalls()
    call_id = pending.open("alice", "t1")
    assert pending.resolve("alice", "t1", call_id, "early")
    assert pending.wait("alice", "t1", call_id, timeout=1) == "early"


def test_resolve_is_owner_and_thread_scoped():
    pending = PendingCalls()
    call_id = pending.open("alice", "t1")
    assert not pending.resolve("mallory", "t1", call_id, "x")
    assert not pending.resolve("alice", "t2", call_id, "x")
    assert not pending.resolve("alice", "t1", "ct_guessed", "x")
    assert pending.resolve("alice", "t1", call_id, "ok")
    assert not pending.resolve("alice", "t1", call_id, "twice")


def test_wait_times_out_and_refuses_a_late_answer():
    pending = PendingCalls()
    call_id = pending.open("alice", "t1")
    assert pending.wait("alice", "t1", call_id, timeout=0.3) is None
    assert not pending.resolve("alice", "t1", call_id, "too late")


def test_session_reports_timeout_and_stop():
    pending = PendingCalls()
    session = ClientToolSession(pending, "alice", "t1", parse_client_tools([LOOKUP], ()), timeout=0.3)
    assert "did not return a result within 0.3s" in session.wait(session.open())

    cancel = CancelToken()
    session = ClientToolSession(
        pending, "alice", "t1", parse_client_tools([LOOKUP], ()), timeout=30, cancel=cancel
    )
    call_id = session.open()
    threading.Timer(0.2, cancel.cancel).start()
    started = time.monotonic()
    assert session.wait(call_id) == "Stopped at the user's request."
    assert time.monotonic() - started < 5


def test_session_caps_the_result_and_closes_open_calls():
    pending = PendingCalls()
    session = ClientToolSession(
        pending, "alice", "t1", parse_client_tools([LOOKUP], ()), max_chars=100
    )
    call_id = session.open()
    pending.resolve("alice", "t1", call_id, "x" * 1000)
    assert len(session.wait(call_id)) < 400

    session.open()
    assert len(pending) == 1
    session.close()
    assert len(pending) == 0


# ---------------------------------------------------------------------------
# The agent loop
# ---------------------------------------------------------------------------


def test_agent_yields_the_call_then_waits_for_its_result():
    pending = PendingCalls()
    model = ToolThenEchoModel()
    agent, executed = _agent(model)
    agent.client_tools = ClientToolSession(
        pending, "alice", "t1", parse_client_tools([LOOKUP], ()), timeout=5
    )

    events = agent.run_stream("question")
    seen = []
    for ev in events:
        seen.append(ev)
        if ev.kind == "client_tool_call":
            assert ev.data["name"] == "lookup"
            assert ev.data["arguments"] == {"q": "deploy"}
            # The server's own id, never the model's (empty here).
            assert ev.data["call_id"].startswith("ct_")
            pending.resolve("alice", "t1", ev.data["call_id"], "three hits")
    answer = "".join(ev.data["content"] for ev in seen if ev.kind == "token")
    assert answer == "Client said: three hits"
    assert executed == []  # never reached the server's executor
    assert model.offered[0] == ["lookup"]


def test_agent_without_client_tools_offers_none():
    model = ToolThenEchoModel()
    agent, _ = _agent(model)
    answer = "".join(ev.data.get("content", "") for ev in agent.run_stream("question"))
    assert answer == "No tool offered."
    assert model.offered == [[]]


# ---------------------------------------------------------------------------
# Over the API
# ---------------------------------------------------------------------------


@pytest.fixture
def app(tmp_path):
    cfg = Config(
        data_dir=tmp_path / "data",
        store_path=tmp_path / "data" / "store.bson",
        model_base="http://127.0.0.1:0/v1",
        model_key="test",
        secret_key="test-secret",
    )
    cfg.client_tool_timeout = 5
    app = create_app(cfg=cfg)
    state = get_state(app)
    admin = create_admin(state.store, "admin", "admin-pass")
    state.auth.create_user(admin, "alice", "alice-pass")
    state.auth.create_user(admin, "bob", "bob-pass")
    agent, _ = _agent(ToolThenEchoModel())
    state.agent = agent
    return app


@pytest.fixture
def state(app):
    return get_state(app)


def _key(state, username):
    user = state.store.get_user_by_username(username)
    return state.api_keys.create(user, "test")[0]


@pytest.fixture
def alice(state):
    return {"Authorization": f"Bearer {_key(state, 'alice')}"}


@pytest.fixture
def thread(state):
    return state.store.create_thread("alice", "Tools")["_id"]


@pytest.fixture
def server(app):
    srv = make_server("127.0.0.1", 0, app, threaded=True)
    worker = threading.Thread(target=srv.serve_forever, daemon=True)
    worker.start()
    yield f"http://127.0.0.1:{srv.server_port}/api/v1"
    srv.shutdown()
    worker.join(timeout=5)


def test_non_streaming_turn_cannot_take_client_tools(app, alice, thread, state):
    resp = app.test_client().post(
        f"/api/v1/threads/{thread}/messages",
        json={"content": "hi", "stream": False, "client_tools": [LOOKUP]},
        headers=alice,
    )
    assert resp.status_code == 400
    assert "streaming" in resp.get_json()["error"]["message"]
    assert state.store.get_thread(thread)["messages"] == []


def test_invalid_client_tools_are_refused_before_writing(app, alice, thread, state):
    resp = app.test_client().post(
        f"/api/v1/threads/{thread}/messages",
        json={"content": "hi", "stream": True, "client_tools": [{"name": "web_search"}]},
        headers=alice,
    )
    assert resp.status_code == 400
    assert state.store.get_thread(thread)["messages"] == []


def test_unknown_call_is_404(app, alice, thread):
    resp = app.test_client().post(
        f"/api/v1/threads/{thread}/tool_results/ct_nope", json={"content": "x"}, headers=alice
    )
    assert resp.status_code == 404
    assert resp.get_json()["error"]["code"] == "tool_call_not_found"


def _post(url, body, headers):
    """POST JSON with the standard library; returns the status code."""
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), method="POST",
        headers={**headers, "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status
    except urllib.error.HTTPError as e:
        return e.code


def _stream(server, thread, headers, on_call):
    """Run a streamed turn with LOOKUP offered; *on_call(call)* answers it
    while the stream is still open, as a real client would."""
    req = urllib.request.Request(
        f"{server}/threads/{thread}/messages",
        data=json.dumps({"content": "find it", "stream": True, "client_tools": [LOOKUP]}).encode(),
        method="POST",
        headers={**headers, "Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    events = []
    with urllib.request.urlopen(req, timeout=30) as resp:
        assert resp.status == 200
        raw = ""
        for line in resp:
            raw += line.decode()
            if line.strip():
                continue
            for ev in collect_events([raw]):
                events.append(ev)
                if ev["event"] == "client_tool_call":
                    on_call(ev["data"])
            raw = ""
    return events


def test_round_trip_over_http(server, alice, thread, state):
    def answer(call):
        assert call["name"] == "lookup"
        url = f"{server}/threads/{thread}/tool_results/{call['call_id']}"
        assert _post(url, {"content": "found the deploy notes"}, alice) == 204

    events = _stream(server, thread, alice, answer)
    tokens = "".join(e["data"]["content"] for e in events if e["event"] == "token")
    assert tokens == "Client said: found the deploy notes"
    final = [e for e in events if e["event"] == "message"][-1]["data"]
    assert final["message"]["content"] == "Client said: found the deploy notes"
    assert len(state.pending_calls) == 0


def test_another_user_cannot_answer_the_call(server, alice, thread, state):
    bob = {"Authorization": f"Bearer {_key(state, 'bob')}"}
    codes = []

    def answer(call):
        url = f"{server}/threads/{thread}/tool_results/{call['call_id']}"
        # Bob does not own the thread at all: 404 like any other thread of Alice's.
        codes.append(_post(url, {"content": "spoofed"}, bob))
        codes.append(_post(url, {"content": "real"}, alice))

    events = _stream(server, thread, alice, answer)
    assert codes == [404, 204]
    tokens = "".join(e["data"]["content"] for e in events if e["event"] == "token")
    assert tokens == "Client said: real"


def test_unanswered_call_times_out_and_the_turn_finishes(server, alice, thread, state):
    state.config.client_tool_timeout = 0.5
    events = _stream(server, thread, alice, lambda call: None)
    tokens = "".join(e["data"]["content"] for e in events if e["event"] == "token")
    assert "did not return a result" in tokens
    assert state.cancels.active("alice", thread) is None
    assert len(state.pending_calls) == 0
