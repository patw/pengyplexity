"""A searchable index of the Discord messages the bot can see.

The bot hands the model the last few channel messages with every question,
but "what did Sam say about the deploy last week?" reaches further back than
that. Discord does not let a bot account use its own message search, so the
bot keeps one: every message in the channels it serves is recorded here as it
arrives (and updated or dropped when it is edited or deleted), and a
background pass on startup catches up on what was posted while it was away.

The model searches it through ``search_channel_history``, a *client tool*: it
is offered to the server with each question, and when the model calls it the
call comes back to the bot to run (see ``core/clienttools.py``). That keeps
Discord entirely on the bot's side — the server never needs a Discord token —
and keeps the search inside what the person asking can see: the bot works out
which channels they can read before it searches, so a private channel the bot
is in never leaks into an answer for someone who is not.

Stored with moofile like the rest of Pengyplexity, one document per message,
with a BM25 index on the text. Nothing here imports discord.py — the bot turns
messages into plain records — so the offline test suite can use it directly.

What is kept, and what is not:

* Messages in the channels the bot answers in (``PENGYPLEXITY_DISCORD_CHANNELS``,
  every channel when unset), and the public threads under them.
* Never DMs, private threads, or the bot's own answers (those are already in
  the Pengyplexity thread they belong to).
* Only text, the names of attached files, and who posted it when.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import moofile
import moofile.errors

TOOL_NAME = "search_channel_history"
DEFAULT_LIMIT = 10
MAX_LIMIT = 25
# One message's text in a search result; the rest is behind its link.
MAX_RESULT_CHARS = 500
# How many of an author's index entries are read to learn their user ids.
_AUTHOR_SCAN = 200

SCOPES = ("channel", "server")


def jump_url(guild_id: int, channel_id: int, message_id: int) -> str:
    return f"https://discord.com/channels/{guild_id}/{channel_id}/{message_id}"


def _utc(value: datetime) -> datetime:
    # moofile hands datetimes back naive; they were written as UTC.
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value


def _name_key(name: str) -> str:
    return name.strip().lstrip("@").casefold()


@dataclass(frozen=True)
class Scope:
    """Which rooms one search may look in, as the asker is allowed to see them.

    A *room* is a channel together with its threads: a message posted in a
    thread is filed under the thread's parent, so "this channel" covers the
    discussions that spun off it.
    """

    rooms: Tuple[int, ...]
    label: str


class HistoryIndex:
    """The moofile store of indexed messages."""

    def __init__(self, path: Path | str) -> None:
        path = Path(path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._col = moofile.Collection(
            str(path),
            indexes=["message_id", "channel_id", "room_id", "author_id",
                     "author_handle_key", "author_name_key"],
            text_indexes=["content"],
        )

    # -- Writing --------------------------------------------------------------

    @staticmethod
    def _doc(record: Dict[str, Any]) -> Dict[str, Any]:
        doc = dict(record)
        doc["author_handle_key"] = _name_key(doc.get("author_handle", ""))
        doc["author_name_key"] = _name_key(doc.get("author_name", ""))
        return doc

    def add(self, record: Dict[str, Any]) -> bool:
        """Index one message record; False if it was already indexed."""
        return self.add_many([record]) == 1

    def add_many(self, records: Iterable[Dict[str, Any]]) -> int:
        """Index several message records, skipping any already present (the
        startup catch-up and the live feed can both deliver a message)."""
        records = [r for r in records if r.get("content")]
        if not records:
            return 0
        ids = [int(r["message_id"]) for r in records]
        present = {d["message_id"] for d in self._col.find({"message_id": {"$in": ids}}).to_list()}
        fresh, seen = [], set(present)
        for record in records:
            if record["message_id"] in seen:
                continue
            seen.add(record["message_id"])
            fresh.append(self._doc(record))
        if fresh:
            self._col.insert_many(fresh)
        return len(fresh)

    def edit(self, message_id: int, content: str) -> bool:
        """Replace an indexed message's text. An edit that empties it — the
        text deleted, only an attachment left unnamed — drops it instead."""
        if not content.strip():
            return self.delete([message_id]) > 0
        try:
            self._col.update_one({"message_id": int(message_id)}, set={"content": content})
        except moofile.errors.DocumentNotFoundError:
            return False
        return True

    def delete(self, message_ids: Iterable[int]) -> int:
        ids = [int(i) for i in message_ids]
        if not ids:
            return 0
        return self._col.delete_many({"message_id": {"$in": ids}})

    # -- Reading --------------------------------------------------------------

    def newest_id(self, channel_id: int, below: Optional[int] = None) -> Optional[int]:
        """The newest message indexed from one channel, where a catch-up
        resumes. *below* ignores messages from that id on — the ones the live
        feed has added since startup, which would otherwise make the catch-up
        skip everything posted while the bot was away."""
        flt: Dict[str, Any] = {"channel_id": int(channel_id)}
        if below is not None:
            flt["message_id"] = {"$lt": int(below)}
        found = self._col.find(flt).sort("message_id", descending=True).limit(1).to_list()
        return int(found[0]["message_id"]) if found else None

    def oldest(self, rooms: Sequence[int]) -> Optional[datetime]:
        found = (
            self._col.find({"room_id": {"$in": [int(r) for r in rooms]}})
            .sort("message_id").limit(1).to_list()
        )
        return _utc(found[0]["created"]) if found else None

    def count(self) -> int:
        return self._col.count()

    def _author_ids(self, rooms: List[int], author: str) -> List[int]:
        """The user ids an author filter means: a mention or bare id, else every
        user whose @handle or display name is exactly *author* (any case)."""
        raw = author.strip()
        digits = raw.strip("<@!>")
        if digits.isdigit():
            return [int(digits)]
        key = _name_key(raw)
        ids = set()
        for field in ("author_handle_key", "author_name_key"):
            docs = self._col.find({"room_id": {"$in": rooms}, field: key}).limit(_AUTHOR_SCAN).to_list()
            ids.update(int(d["author_id"]) for d in docs)
        return sorted(ids)

    def search(
        self,
        rooms: Sequence[int],
        query: str = "",
        *,
        author: str = "",
        after: Optional[datetime] = None,
        before: Optional[datetime] = None,
        limit: int = DEFAULT_LIMIT,
        exclude: Iterable[int] = (),
    ) -> List[Dict[str, Any]]:
        """Messages in *rooms* matching *query* (BM25, best first), or the most
        recent ones when there is no query. *exclude* drops messages by id —
        the question itself, which is indexed before it is answered."""
        rooms = [int(r) for r in rooms]
        if not rooms:
            return []
        flt: Dict[str, Any] = {"room_id": {"$in": rooms}}
        if author.strip():
            ids = self._author_ids(rooms, author)
            if not ids:
                return []
            flt["author_id"] = {"$in": ids}
        span: Dict[str, Any] = {}
        if after is not None:
            span["$gte"] = after
        if before is not None:
            span["$lt"] = before
        if span:
            flt["created"] = span
        excluded = {int(i) for i in exclude}
        want = limit + len(excluded)
        if query.strip():
            hits = [doc for doc, _score in self._col.find(flt).text_search("content", query, limit=want).to_list()]
        else:
            hits = self._col.find(flt).sort("message_id", descending=True).limit(want).to_list()
        return [h for h in hits if h["message_id"] not in excluded][:limit]

    def close(self) -> None:
        self._col.close()


# ---------------------------------------------------------------------------
# The tool
# ---------------------------------------------------------------------------


def tool_schema(today: date, here: str) -> Dict[str, Any]:
    """The ``search_channel_history`` definition sent with a question.

    Built per question so it can say what day it is — the model has to turn
    "last week" into dates — and which channel "this channel" is.
    """
    return {
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": (
                "Search older messages in this Discord server — further back than the "
                "recent messages you were given with the question. Use it when someone "
                "asks what was said, decided, shared or asked earlier ('what did Sam "
                "say about the deploy?', 'find the link someone posted last week'). "
                "Matches words, not meaning, so try the distinctive words the message "
                "would contain, and search again with other words if nothing fits. "
                "Leave 'query' empty to list the most recent messages that match the "
                "other filters (e.g. everything one person said yesterday). Results "
                "carry a link to each message; cite the ones you use. "
                f"Today is {today.isoformat()} (UTC). The question was asked in {here}."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Words to search for. Empty: most recent messages.",
                    },
                    "scope": {
                        "type": "string",
                        "enum": list(SCOPES),
                        "description": (
                            f"'channel' (default): {here} and its threads. 'server': "
                            "every channel the person asking can read."
                        ),
                    },
                    "author": {
                        "type": "string",
                        "description": "Only messages from this person: @handle or display name.",
                    },
                    "after": {
                        "type": "string",
                        "description": "Only messages on or after this date, YYYY-MM-DD.",
                    },
                    "before": {
                        "type": "string",
                        "description": "Only messages before this date, YYYY-MM-DD.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": f"How many messages to return, 1-{MAX_LIMIT} (default {DEFAULT_LIMIT}).",
                    },
                },
                "required": [],
            },
        },
    }


class ToolInputError(ValueError):
    """An argument the model sent is unusable; the message tells it why."""


def _parse_day(value: Any, name: str) -> Optional[datetime]:
    if value in (None, ""):
        return None
    text = str(value).strip()
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        try:
            parsed = datetime.combine(date.fromisoformat(text[:10]), time())
        except ValueError:
            raise ToolInputError(f"'{name}' must be a date like 2026-01-31 (got {text!r}).") from None
    return _utc(parsed)


def _parse_limit(value: Any) -> int:
    if value in (None, ""):
        return DEFAULT_LIMIT
    try:
        return max(1, min(MAX_LIMIT, int(value)))
    except (TypeError, ValueError):
        return DEFAULT_LIMIT


def _one_line(text: str) -> str:
    text = " ".join(text.split())
    if len(text) > MAX_RESULT_CHARS:
        text = text[:MAX_RESULT_CHARS].rstrip() + "…"
    return text


def format_results(docs: List[Dict[str, Any]], scope: Scope, oldest: Optional[datetime]) -> str:
    if not docs:
        since = f" back to {oldest:%Y-%m-%d}" if oldest else ""
        return (
            f"No messages matched in {scope.label}. The search covers what this bot "
            f"has seen there{since}; try other words, a wider date range, or scope "
            "'server'."
        )
    lines = [f"{len(docs)} message(s) from {scope.label}, best match first:"]
    for doc in docs:
        when = _utc(doc["created"]).strftime("%Y-%m-%d %H:%M")
        who = doc.get("author_name") or doc.get("author_handle") or "someone"
        handle = doc.get("author_handle")
        if handle and handle != who:
            who = f"{who} (@{handle})"
        link = jump_url(doc["guild_id"], doc["channel_id"], doc["message_id"])
        lines.append(
            f"- [{when} UTC] #{doc.get('channel_name') or 'channel'} — {who}: "
            f"{_one_line(doc['content'])}\n  {link}"
        )
    return "\n".join(lines)


class SearchTool:
    """``search_channel_history`` for one question.

    *scopes* maps a scope name to the :class:`Scope` the asker may search —
    the bot computes it from Discord permissions, which is why this is built
    per question rather than once.
    """

    name = TOOL_NAME

    def __init__(
        self,
        index: HistoryIndex,
        scopes: Callable[[str], Scope],
        here: str,
        *,
        exclude: Iterable[int] = (),
        today: Optional[date] = None,
    ) -> None:
        self.index = index
        self.scopes = scopes
        self.here = here
        self.exclude = tuple(exclude)
        self.today = today or datetime.now(timezone.utc).date()

    @property
    def schemas(self) -> List[Dict[str, Any]]:
        return [tool_schema(self.today, self.here)]

    async def run(self, name: str, args: Dict[str, Any]) -> str:
        if name != TOOL_NAME:
            return f"Unknown tool: {name}"
        args = args if isinstance(args, dict) else {}
        scope_name = str(args.get("scope") or "channel").strip().lower()
        if scope_name not in SCOPES:
            return f"'scope' must be one of: {', '.join(SCOPES)}."
        try:
            after = _parse_day(args.get("after"), "after")
            before = _parse_day(args.get("before"), "before")
        except ToolInputError as e:
            return str(e)
        scope = self.scopes(scope_name)
        docs = self.index.search(
            scope.rooms,
            str(args.get("query") or ""),
            author=str(args.get("author") or ""),
            after=after,
            before=before,
            limit=_parse_limit(args.get("limit")),
            exclude=self.exclude,
        )
        oldest = None if docs else self.index.oldest(scope.rooms)
        return format_results(docs, scope, oldest)
