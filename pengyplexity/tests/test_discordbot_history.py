"""Tests for the Discord bot's message index and its search tool
(``discordbot/history.py``), and the tool's round trip through a real
Pengyplexity app: the model calls it, the bot runs it, the answer uses it."""

from __future__ import annotations

import asyncio
import threading
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from pengyplexity.discordbot.history import (
    MAX_LIMIT,
    TOOL_NAME,
    HistoryIndex,
    Scope,
    SearchTool,
    jump_url,
    tool_schema,
)

GUILD = 900
GENERAL, RANDOM, SECRET = 1, 2, 3
DEPLOY_THREAD = 11  # a thread under #general
T0 = datetime(2026, 10, 1, 12, 0, tzinfo=timezone.utc)

_ids = iter(range(100, 10_000))


def record(content, *, channel=GENERAL, room=None, author=(7, "Sam", "sammy"), at=T0, name=None):
    author_id, display, handle = author
    return {
        "message_id": next(_ids),
        "channel_id": channel,
        "room_id": room or channel,
        "guild_id": GUILD,
        "channel_name": name or {GENERAL: "general", RANDOM: "random", SECRET: "secret"}.get(channel, "deploys"),
        "author_id": author_id,
        "author_name": display,
        "author_handle": handle,
        "content": content,
        "created": at,
    }


PAT = (8, "Pat W", "patw")


@pytest.fixture
def index(tmp_path):
    idx = HistoryIndex(tmp_path / "history.bson")
    yield idx
    idx.close()


@pytest.fixture
def seeded(index):
    docs = [
        record("the deploy broke because of the redis cache", author=PAT),
        record("redis is fine, the deploy script was wrong", at=T0 + timedelta(days=2)),
        record("lunch at noon?", at=T0 + timedelta(days=3)),
        record("thread talk about redis failover", channel=DEPLOY_THREAD, room=GENERAL, at=T0 + timedelta(days=4)),
        record("random redis meme", channel=RANDOM, at=T0 + timedelta(days=1)),
        record("secret redis plans", channel=SECRET, author=PAT),
    ]
    index.add_many(docs)
    return docs


def contents(docs):
    return [d["content"] for d in docs]


# ---------------------------------------------------------------------------
# HistoryIndex
# ---------------------------------------------------------------------------


def test_add_skips_duplicates_and_empty_messages(index):
    doc = record("hello there")
    assert index.add(doc)
    assert not index.add(doc)
    assert index.add_many([doc, record(""), record("second")]) == 1
    assert index.count() == 2


def test_search_ranks_by_relevance_within_the_rooms_given(seeded, index):
    found = index.search([GENERAL], "redis deploy")
    # Both words beat one; these two tie, and a tie's order is moofile's to pick.
    assert set(contents(found)[:2]) == {
        "the deploy broke because of the redis cache",
        "redis is fine, the deploy script was wrong",
    }
    assert contents(found)[2] == "thread talk about redis failover"
    assert contents(index.search([GENERAL], "redis cache"))[0] == (
        "the deploy broke because of the redis cache"
    )
    # A thread's messages are searched with its parent channel...
    assert "thread talk about redis failover" in contents(index.search([GENERAL], "failover"))
    # ...and other rooms are not searched at all.
    assert not index.search([GENERAL], "meme")
    assert contents(index.search([GENERAL, RANDOM], "meme")) == ["random redis meme"]
    assert index.search([], "redis") == []


def test_no_query_lists_the_most_recent(seeded, index):
    found = index.search([GENERAL], limit=2)
    assert contents(found) == ["thread talk about redis failover", "lunch at noon?"]


@pytest.mark.parametrize("author", ["patw", "@PatW", "pat w", "<@8>", "8"])
def test_author_by_handle_display_name_mention_or_id(seeded, index, author):
    assert contents(index.search([GENERAL], "redis", author=author)) == [
        "the deploy broke because of the redis cache"
    ]


def test_unknown_author_finds_nothing(seeded, index):
    assert index.search([GENERAL], "redis", author="nobody") == []
    # An author only known from a room the search may not see is unknown here.
    assert index.search([RANDOM], "", author="patw") == []


def test_date_span(seeded, index):
    after = T0 + timedelta(days=2)
    before = T0 + timedelta(days=4)
    assert contents(index.search([GENERAL], after=after, before=before)) == [
        "lunch at noon?",
        "redis is fine, the deploy script was wrong",
    ]


def test_exclude_drops_messages_but_keeps_the_limit(seeded, index):
    newest = seeded[3]["message_id"]
    found = index.search([GENERAL], limit=2, exclude=[newest])
    assert contents(found) == ["lunch at noon?", "redis is fine, the deploy script was wrong"]


def test_edit_reindexes_and_emptying_deletes(seeded, index):
    lunch = seeded[2]["message_id"]
    assert index.edit(lunch, "lunch moved to one, the cafeteria")
    assert contents(index.search([GENERAL], "cafeteria")) == ["lunch moved to one, the cafeteria"]
    assert not index.search([GENERAL], "noon")
    assert index.edit(lunch, "   ")
    assert not index.search([GENERAL], "cafeteria")
    assert not index.edit(424242, "never indexed")


def test_delete(seeded, index):
    assert index.delete([d["message_id"] for d in seeded[:2]]) == 2
    assert index.delete([]) == 0
    assert "the deploy broke because of the redis cache" not in contents(index.search([GENERAL], "deploy"))


def test_newest_id_and_oldest(seeded, index):
    assert index.newest_id(GENERAL) == seeded[2]["message_id"]
    assert index.newest_id(4242) is None
    assert index.newest_id(GENERAL, below=seeded[2]["message_id"]) == seeded[1]["message_id"]
    assert index.oldest([GENERAL]) == T0
    assert index.oldest([4242]) is None


def test_survives_a_reopen(tmp_path):
    path = tmp_path / "history.bson"
    idx = HistoryIndex(path)
    idx.add(record("persisted words"))
    idx.close()
    idx = HistoryIndex(path)
    assert contents(idx.search([GENERAL], "persisted")) == ["persisted words"]
    idx.close()


# ---------------------------------------------------------------------------
# SearchTool
# ---------------------------------------------------------------------------


def make_tool(index, readable=(GENERAL, RANDOM), exclude=()):
    asked = []

    def scopes(name):
        asked.append(name)
        if name == "server":
            return Scope(tuple(readable), "the channels Pat W (@patw) can read")
        return Scope((GENERAL,), "#general")

    tool = SearchTool(index, scopes, "#general", exclude=exclude, today=date(2026, 10, 19))
    return tool, asked


def run(coro):
    return asyncio.run(coro)


def test_schema_names_the_day_and_the_channel():
    schema = tool_schema(date(2026, 10, 19), "#general")["function"]
    assert schema["name"] == TOOL_NAME
    assert "Today is 2026-10-19" in schema["description"]
    assert "#general" in schema["parameters"]["properties"]["scope"]["description"]


def test_tool_formats_results_with_links(seeded, index):
    tool, asked = make_tool(index)
    text = run(tool.run(TOOL_NAME, {"query": "redis cache"}))
    assert asked == ["channel"]
    first = seeded[0]
    assert text.startswith("3 message(s) from #general")
    assert "[2026-10-01 12:00 UTC] #general — Pat W (@patw): the deploy broke" in text
    assert jump_url(GUILD, GENERAL, first["message_id"]) in text


def test_server_scope_is_only_what_the_asker_can_read(seeded, index):
    tool, asked = make_tool(index)
    text = run(tool.run(TOOL_NAME, {"query": "redis", "scope": "server", "limit": 25}))
    assert asked == ["server"]
    assert "random redis meme" in text
    assert "secret" not in text


def test_tool_date_and_limit_arguments(seeded, index):
    tool, _ = make_tool(index)
    text = run(tool.run(TOOL_NAME, {"after": "2026-10-03", "before": "2026-10-04T00:00:00Z"}))
    assert text.startswith("1 message(s)") and "redis is fine" in text
    text = run(tool.run(TOOL_NAME, {"limit": 1}))
    assert text.startswith("1 message(s)")
    text = run(tool.run(TOOL_NAME, {"limit": "lots"}))
    assert text.startswith("4 message(s)")  # the default, 10, is more than there are
    assert MAX_LIMIT == 25


@pytest.mark.parametrize("args, message", [
    ({"after": "last tuesday"}, "'after' must be a date"),
    ({"scope": "galaxy"}, "'scope' must be one of"),
])
def test_tool_explains_bad_arguments(index, args, message):
    tool, _ = make_tool(index)
    assert message in run(tool.run(TOOL_NAME, args))


def test_no_results_says_how_far_back_the_index_goes(seeded, index):
    tool, _ = make_tool(index)
    text = run(tool.run(TOOL_NAME, {"query": "kubernetes"}))
    assert text.startswith("No messages matched in #general")
    assert "back to 2026-10-01" in text


def test_tool_excludes_the_question_itself(index):
    question = record("what did we decide about redis?")
    index.add(question)
    tool, _ = make_tool(index, exclude=[question["message_id"]])
    assert run(tool.run(TOOL_NAME, {"query": "redis"})).startswith("No messages matched")


def test_tool_refuses_other_names(index):
    tool, _ = make_tool(index)
    assert run(tool.run("web_search", {})) == "Unknown tool: web_search"


# ---------------------------------------------------------------------------
# End to end: model → server → bot → index → model → Discord
# ---------------------------------------------------------------------------


def test_the_model_searches_history_through_the_bot(tmp_path, seeded, index):
    pytest.importorskip("aiohttp")
    from werkzeug.serving import make_server

    from pengyplexity.app import create_app, get_state
    from pengyplexity.config import Config
    from pengyplexity.core.agent import Agent
    from pengyplexity.core.auth import create_admin
    from pengyplexity.discordbot.apiclient import PengyplexityClient
    from pengyplexity.discordbot.conversations import ConversationMap, channel_key
    from pengyplexity.discordbot.session import answer_question
    from pengyplexity.tests.test_clienttools import ToolThenEchoModel
    from pengyplexity.tests.test_discordbot_session import FakeSurface

    cfg = Config(
        data_dir=tmp_path / "data",
        store_path=tmp_path / "data" / "store.bson",
        model_base="http://127.0.0.1:0/v1",
        model_key="test",
        secret_key="test-secret",
    )
    app = create_app(cfg=cfg)
    state = get_state(app)
    admin = create_admin(state.store, "admin", "admin-pass")
    state.auth.create_user(admin, "discordbot", "bot-pass")
    model = ToolThenEchoModel(tool=TOOL_NAME, arguments={"query": "redis cache", "author": "patw"})
    state.agent = Agent(model=model, tool_executor=lambda *a: "unused", workspace=Path("."))
    key = state.api_keys.create(state.store.get_user_by_username("discordbot"), "discord")[0]

    srv = make_server("127.0.0.1", 0, app, threaded=True)
    worker = threading.Thread(target=srv.serve_forever, daemon=True)
    worker.start()
    conversations = ConversationMap(tmp_path / "bot" / "discord.bson")
    surface = FakeSurface()
    tool, _ = make_tool(index)
    try:
        async def ask():
            async with PengyplexityClient(f"http://127.0.0.1:{srv.server_port}", key) as api:
                return await answer_question(
                    api, conversations, channel_key(GENERAL), "what broke the deploy?",
                    surface, max_upload_bytes=1 << 20, tools=tool,
                )

        outcome = run(ask())
    finally:
        conversations.close()
        srv.shutdown()
        worker.join(timeout=5)

    assert outcome.error is None
    text, _uploads = surface.delivered[-1]
    assert text.startswith("Client said: 1 message(s) from #general")
    assert "the deploy broke because of the redis cache" in text
    assert jump_url(GUILD, GENERAL, seeded[0]["message_id"]) in text
    assert [TOOL_NAME] in model.offered
    assert len(state.pending_calls) == 0
