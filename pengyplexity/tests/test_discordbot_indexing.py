"""Tests for how the Discord bot feeds its search index and scopes searches:
which messages are kept, how edits and deletes reach the index, the startup
catch-up, and which channels a search may look in for the person asking.

Discord is replaced by small fakes; the bot itself is the real class.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

discord = pytest.importorskip("discord")

from pengyplexity.discordbot.bot import PengyplexityBot  # noqa: E402
from pengyplexity.discordbot.history import TOOL_NAME, HistoryIndex  # noqa: E402

BOT_ID = 1
T0 = datetime(2026, 10, 1, 12, 0, tzinfo=timezone.utc)


class FakeMember:
    def __init__(self, uid, name, display=None, bot=False):
        self.id = uid
        self.name = name
        self.display_name = display or name
        self.bot = bot


class FakeGuild:
    def __init__(self, gid=500):
        self.id = gid
        self.channels = []
        self.threads = []
        self.me = FakeMember(BOT_ID, "pengy", bot=True)


class FakeChannel:
    def __init__(self, guild, cid, name, readable_by=None, history=()):
        self.guild = guild
        self.id = cid
        self.name = name
        self.parent_id = None
        # Who may read it; None = everyone.
        self.readable_by = readable_by
        self._history = list(history)
        self.history_calls = []
        guild.channels.append(self)

    def permissions_for(self, member):
        ok = self.readable_by is None or member.id in self.readable_by
        return SimpleNamespace(read_messages=ok, read_message_history=ok)

    async def history(self, limit, after=None, oldest_first=None):
        self.history_calls.append({"limit": limit, "after": getattr(after, "id", None)})
        newest_first = sorted(self._history, key=lambda m: m.id, reverse=True)
        floor = getattr(after, "id", 0)
        for msg in [m for m in newest_first if m.id > floor][:limit]:
            yield msg


class FakeThread(FakeChannel):
    def __init__(self, guild, cid, name, parent, private=False, history=()):
        super().__init__(guild, cid, name, history=history)
        guild.channels.remove(self)
        guild.threads.append(self)
        self.parent = parent
        self.parent_id = parent.id
        self.private = private

    def is_private(self):
        return self.private


class FakeDM:
    def __init__(self):
        self.id = 777
        self.guild = None


_ids = iter(range(10_000, 99_999))


def snowflake(when):
    return discord.utils.time_snowflake(when)


def message(channel, content, author=None, *, kind=None, attachments=(), mentions=(), mid=None):
    return SimpleNamespace(
        id=mid or next(_ids),
        channel=channel,
        guild=getattr(channel, "guild", None),
        author=author or FakeMember(7, "sammy", "Sam"),
        content=content,
        type=kind or discord.MessageType.default,
        attachments=[SimpleNamespace(filename=f) for f in attachments],
        mentions=list(mentions),
        role_mentions=[],
        channel_mentions=[],
        raw_mentions=[m.id for m in mentions],
        reference=None,
        created_at=T0,
    )


@pytest.fixture(autouse=True)
def fake_discord(monkeypatch):
    monkeypatch.setattr(discord, "Thread", FakeThread)
    monkeypatch.setattr(discord, "DMChannel", FakeDM)
    monkeypatch.setattr(discord, "Member", FakeMember)


@pytest.fixture
def index(tmp_path):
    idx = HistoryIndex(tmp_path / "history.bson")
    yield idx
    idx.close()


@pytest.fixture
def guild():
    return FakeGuild()


def make_bot(monkeypatch, tmp_path, index, guild, channel_ids=frozenset(), backfill=1000):
    from pengyplexity.discordbot.conversations import ConversationMap

    monkeypatch.setattr(PengyplexityBot, "user", SimpleNamespace(id=BOT_ID), raising=False)
    monkeypatch.setattr(PengyplexityBot, "guilds", [guild], raising=False)
    config = SimpleNamespace(
        channel_ids=channel_ids, allow_dms=True, user_rate_limit=0, search=True,
        search_index_path=None, state_path=tmp_path / "discord.bson", backfill=backfill,
    )
    conversations = ConversationMap(tmp_path / "discord.bson")
    bot = PengyplexityBot(config, api=SimpleNamespace(), conversations=conversations, history=index)
    return bot


@pytest.fixture
def bot(monkeypatch, tmp_path, index, guild):
    return make_bot(monkeypatch, tmp_path, index, guild)


def run(coro):
    return asyncio.run(coro)


def searched(index, rooms, query=""):
    return [d["content"] for d in index.search(rooms, query, limit=25)]


# ---------------------------------------------------------------------------
# What is kept
# ---------------------------------------------------------------------------


def test_records_a_channel_message_with_names_resolved(bot, index, guild):
    general = FakeChannel(guild, 10, "general")
    pat = FakeMember(8, "patw", "Pat W")
    msg = message(general, "ask <@8> about it", attachments=["plan.pdf"], mentions=[pat])
    record = bot._record(msg)
    assert record["content"] == "ask @Pat W about it [attached plan.pdf]"
    assert record["room_id"] == 10 and record["channel_name"] == "general"
    assert record["author_name"] == "Sam" and record["author_handle"] == "sammy"
    assert record["guild_id"] == guild.id


def test_a_thread_message_is_filed_under_its_parent(bot, guild):
    general = FakeChannel(guild, 10, "general")
    thread = FakeThread(guild, 11, "deploy talk", general)
    record = bot._record(message(thread, "in the thread"))
    assert record["channel_id"] == 11 and record["room_id"] == 10


@pytest.mark.parametrize("case", ["own", "system", "dm", "private_thread", "empty"])
def test_skipped_messages(bot, guild, case):
    general = FakeChannel(guild, 10, "general")
    msg = {
        "own": lambda: message(general, "my answer", FakeMember(BOT_ID, "pengy", bot=True)),
        "system": lambda: message(general, "", kind=discord.MessageType.pins_add),
        "dm": lambda: message(FakeDM(), "private words"),
        "private_thread": lambda: message(FakeThread(guild, 12, "p", general, private=True), "hush"),
        "empty": lambda: message(general, "   "),
    }[case]()
    assert bot._record(msg) is None


def test_only_the_served_channels_are_kept(monkeypatch, tmp_path, index, guild):
    general = FakeChannel(guild, 10, "general")
    other = FakeChannel(guild, 20, "other")
    bot = make_bot(monkeypatch, tmp_path, index, guild, channel_ids=frozenset({10}))
    assert bot._record(message(general, "kept")) is not None
    assert bot._record(message(other, "not served")) is None
    # A thread counts as its parent channel.
    assert bot._record(message(FakeThread(guild, 11, "t", general), "kept too")) is not None


def test_on_message_indexes_everyone_including_other_bots(bot, index, guild):
    general = FakeChannel(guild, 10, "general")
    run(bot.on_message(message(general, "release 2.0 is out", FakeMember(9, "announcer", bot=True))))
    run(bot.on_message(message(general, "nice")))
    assert searched(index, [10], "release") == ["release 2.0 is out"]
    assert index.count() == 2


# ---------------------------------------------------------------------------
# Edits and deletes
# ---------------------------------------------------------------------------


def test_edit_and_delete_reach_the_index(bot, index, guild):
    general = FakeChannel(guild, 10, "general")
    original = message(general, "meeting on tuesday")
    run(bot.on_message(original))

    edited = message(general, "meeting moved to thursday", mid=original.id)
    payload = SimpleNamespace(message_id=original.id, data={"content": edited.content}, message=edited)
    run(bot.on_raw_message_edit(payload))
    assert searched(index, [10], "thursday") == ["meeting moved to thursday"]
    assert searched(index, [10], "tuesday") == []

    run(bot.on_raw_message_delete(SimpleNamespace(message_id=original.id)))
    assert index.count() == 0


def test_an_edit_to_an_unindexed_message_adds_it(bot, index, guild):
    general = FakeChannel(guild, 10, "general")
    late = message(general, "posted while the bot was down, edited now")
    payload = SimpleNamespace(message_id=late.id, data={"content": late.content}, message=late)
    run(bot.on_raw_message_edit(payload))
    assert index.count() == 1


def test_an_update_without_content_changes_nothing(bot, index, guild):
    general = FakeChannel(guild, 10, "general")
    msg = message(general, "look at this link")
    run(bot.on_message(msg))
    payload = SimpleNamespace(message_id=msg.id, data={"embeds": []}, message=None)
    run(bot.on_raw_message_edit(payload))
    assert searched(index, [10], "link") == ["look at this link"]


def test_bulk_delete(bot, index, guild):
    general = FakeChannel(guild, 10, "general")
    msgs = [message(general, f"spam {i}") for i in range(3)]
    for m in msgs:
        run(bot.on_message(m))
    run(bot.on_raw_bulk_message_delete(SimpleNamespace(message_ids={m.id for m in msgs[:2]})))
    assert searched(index, [10]) == ["spam 2"]


# ---------------------------------------------------------------------------
# Catching up on startup
# ---------------------------------------------------------------------------


def test_catch_up_reads_recent_history_then_resumes_after_it(monkeypatch, tmp_path, index, guild):
    general = FakeChannel(guild, 10, "general")
    general._history = [message(general, f"old message {i}") for i in range(5)]
    hidden = FakeChannel(guild, 20, "staff", readable_by={42})  # the bot can't read it
    hidden._history = [message(hidden, "staff only")]
    thread = FakeThread(guild, 11, "t", general)
    thread._history = [message(thread, "thread history")]
    bot = make_bot(monkeypatch, tmp_path, index, guild, backfill=3)

    run(bot._catch_up())
    # The newest three, not the oldest: a long absence keeps what is recent.
    assert sorted(searched(index, [10], "old")) == ["old message 2", "old message 3", "old message 4"]
    assert searched(index, [10], "thread") == ["thread history"]
    assert hidden.history_calls == []
    assert general.history_calls == [{"limit": 3, "after": None}]

    general._history.append(message(general, "posted while away"))
    run(bot._catch_up())
    assert general.history_calls[-1]["after"] == general._history[4].id
    assert "posted while away" in searched(index, [10])


def test_a_live_message_does_not_hide_the_gap_before_it(monkeypatch, tmp_path, index, guild):
    """The catch-up runs in the background, so a message can arrive live in a
    channel before the catch-up reaches it. Resuming from *that* would skip
    everything posted while the bot was offline."""
    general = FakeChannel(guild, 10, "general")
    seen_last_run = message(general, "seen last run", mid=snowflake(T0))
    index.add(make_bot(monkeypatch, tmp_path, index, guild)._record(seen_last_run))

    bot = make_bot(monkeypatch, tmp_path, index, guild)
    bot._started = T0 + timedelta(hours=2)
    missed = message(general, "posted while offline", mid=snowflake(T0 + timedelta(hours=1)))
    live = message(general, "arrived live", mid=snowflake(T0 + timedelta(hours=3)))
    general._history = [seen_last_run, missed, live]
    run(bot.on_message(live))

    run(bot._catch_up())
    assert general.history_calls[-1]["after"] == seen_last_run.id
    assert "posted while offline" in searched(index, [10])


def test_catch_up_can_be_turned_off(monkeypatch, tmp_path, index, guild):
    general = FakeChannel(guild, 10, "general")
    general._history = [message(general, "old")]
    bot = make_bot(monkeypatch, tmp_path, index, guild, backfill=0)
    run(bot._catch_up())
    assert general.history_calls == [] and index.count() == 0


# ---------------------------------------------------------------------------
# What a search may look in
# ---------------------------------------------------------------------------


def test_channel_scope_is_this_channel_and_its_threads(bot, index, guild):
    general = FakeChannel(guild, 10, "general")
    thread = FakeThread(guild, 11, "deploy talk", general)
    FakeChannel(guild, 20, "random")
    asker = FakeMember(8, "patw", "Pat W")
    tool = bot._search_tool(message(thread, "@pengy what did we say?", asker))
    assert "#general" in tool.schemas[0]["function"]["description"]
    scope = tool.scopes("channel")
    assert scope.rooms == (10,) and scope.label == "#general"


def test_server_scope_is_what_the_asker_can_read(bot, index, guild):
    general = FakeChannel(guild, 10, "general")
    FakeChannel(guild, 20, "random")
    FakeChannel(guild, 30, "staff", readable_by={99})
    asker = FakeMember(8, "patw", "Pat W")
    tool = bot._search_tool(message(general, "@pengy search everywhere", asker))
    scope = tool.scopes("server")
    assert set(scope.rooms) == {10, 20}
    assert "Pat W" in scope.label


def test_server_scope_respects_the_served_channels(monkeypatch, tmp_path, index, guild):
    general = FakeChannel(guild, 10, "general")
    FakeChannel(guild, 20, "random")
    bot = make_bot(monkeypatch, tmp_path, index, guild, channel_ids=frozenset({10}))
    tool = bot._search_tool(message(general, "@pengy hi", FakeMember(8, "patw")))
    assert tool.scopes("server").rooms == (10,)


def test_the_question_itself_is_not_a_result(bot, index, guild):
    general = FakeChannel(guild, 10, "general")
    question = message(general, "@pengy what about redis?", FakeMember(8, "patw"))
    run(bot._catch_up())  # nothing to read; just proves it is harmless
    bot._index(question)
    tool = bot._search_tool(question)
    assert run(tool.run(TOOL_NAME, {"query": "redis"})).startswith("No messages matched")


def test_no_search_in_dms_or_without_an_index(monkeypatch, tmp_path, guild, bot):
    assert bot._search_tool(message(FakeDM(), "hi")) is None
    bot.history = None
    assert bot._search_tool(message(FakeChannel(guild, 10, "general"), "hi")) is None
