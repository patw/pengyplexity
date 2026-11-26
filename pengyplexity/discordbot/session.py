"""One question, from Discord message to delivered answer.

:func:`answer_question` owns the logic — which thread to ask in, following
the stream, collecting artifacts, remembering the answer's messages — and
drives the chat platform only through the small :class:`Surface` interface.
The Discord implementation lives in :mod:`.bot`; the tests use a fake one
against a real Pengyplexity app.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Tuple

from .apiclient import ApiError, ArtifactTooLarge, PengyplexityClient
from .conversations import ConversationMap, message_key
from .render import (
    describe_api_error,
    megabytes,
    penguin_activity,
    render_answer,
)

log = logging.getLogger("pengyplexity.discord")

# Discord allows at most 10 attachments per message.
MAX_UPLOADS = 10


@dataclass
class Upload:
    filename: str
    data: bytes


class ClientTools(Protocol):
    """Tools the bot runs itself when the model calls them (see
    :mod:`.history`)."""

    @property
    def schemas(self) -> List[Dict[str, Any]]:
        """Their definitions, sent with the question."""

    async def run(self, name: str, args: Dict[str, Any]) -> str:
        """Run one call; the text returned is what the model sees."""


class Surface(Protocol):
    """Where a question's progress and answer are shown."""

    async def progress(self, label: str, partial: str) -> None:
        """Show the status line and the answer so far (see
        :func:`~.render.progress_text`). Called often; throttling is the
        surface's job. The length of *partial* is how a surface can tell a
        long answer coming before it is finished."""

    async def rename(self, title: str) -> None:
        """The Pengyplexity thread was just named from this question."""

    async def deliver(self, text: str, uploads: List[Upload]) -> List[int]:
        """Show the final answer; return the ids of the messages it used."""


@dataclass
class Outcome:
    thread_id: Optional[str]
    message_ids: List[int] = field(default_factory=list)
    stopped: bool = False
    error: Optional[str] = None


async def answer_question(
    api: PengyplexityClient,
    conversations: ConversationMap,
    key: str,
    question: str,
    surface: Surface,
    *,
    max_upload_bytes: int,
    title: Optional[str] = None,
    tools: Optional[ClientTools] = None,
    scope: Optional[str] = None,
) -> Outcome:
    """Ask *question* in the thread mapped to *key* (creating one if needed)
    and deliver the answer. API refusals are delivered as a readable message
    rather than raised.

    *title* names a newly created thread. A caller passes it when the question
    text would make a poor title — a channel conversation prefixes the room's
    recent messages, and the server names an unnamed thread from the start of
    its first question.

    *tools* are offered to the model alongside its own, and run here when it
    calls them.

    *scope* names the memory namespace the thread is created in. The bot
    passes ``guild:<id>`` (or ``dm:<user id>``) so memories stay private to
    the server/person that produced them; a conversation already linked to a
    thread from another scope is restarted in this one.
    """
    try:
        try:
            return await _ask(
                api, conversations, key, question, surface, max_upload_bytes, title, tools, scope
            )
        except ApiError as e:
            if e.code != "thread_not_found":
                raise
            # Someone deleted the thread in the web UI. Start the conversation
            # over rather than failing every message from now on.
            log.info("Thread for %s is gone; starting a new one.", key)
            conversations.forget(key)
            return await _ask(
                api, conversations, key, question, surface, max_upload_bytes, title, tools, scope
            )
    except ApiError as e:
        log.warning("API refused a question for %s: %s", key, e)
        ids = await surface.deliver(describe_api_error(e), [])
        return Outcome(None, ids, error=e.code)


async def _thread_for(
    api: PengyplexityClient,
    conversations: ConversationMap,
    key: str,
    title: Optional[str] = None,
    scope: Optional[str] = None,
) -> str:
    thread_id = conversations.thread_for(key)
    wanted = scope or ""
    if thread_id is not None and conversations.scope_for(key) != wanted:
        # The conversation is linked to a thread from another memory scope —
        # a link made before scopes existed, or the bot answered here in a
        # different server. Reading through it would mix the two servers'
        # memories, so start a fresh thread in the right namespace and leave
        # the old one (and its history) where it is.
        log.info(
            "Conversation %s moves to memory scope %r; starting a new thread.",
            key,
            wanted,
        )
        conversations.forget(key)
        thread_id = None
    if thread_id is None:
        thread_id = (await api.create_thread(title, scope=scope))["id"]
        conversations.link(key, thread_id, scope=wanted)
    return thread_id


async def _ask(
    api, conversations, key, question, surface, max_upload_bytes, title=None, tools=None,
    scope=None,
) -> Outcome:
    thread_id = await _thread_for(api, conversations, key, title, scope)
    # Counted before the answer, not after: a turn the model failed halfway
    # through still left its question in the thread, and still has to be
    # replayed on the next one.
    conversations.record_turn(key)

    label, partial = penguin_activity(), ""
    streamed_artifacts: List[Dict[str, Any]] = []
    final: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

    schemas = tools.schemas if tools is not None else None
    async for event, data in api.ask(thread_id, question, client_tools=schemas):
        if event == "title":
            await surface.rename(str(data.get("title") or ""))
        elif event == "activity":
            # The server's precise label ("Searching the web…") is dropped on
            # purpose; see render.penguin_activity.
            label = penguin_activity(exclude=label)
            await surface.progress(label, partial)
        elif event == "token":
            partial += str(data.get("content") or "")
            await surface.progress(label, partial)
        elif event == "client_tool_call":
            # The `activity` event just before it already moved the penguin on.
            await _run_client_tool(api, thread_id, tools, data)
        elif event == "artifact":
            streamed_artifacts.append(data)
        elif event == "error":
            error = str(data.get("message") or "The agent failed.")
        elif event == "message":
            final = data

    # The final `message` event is what was saved. It is missing only if the
    # thread was deleted mid-turn; fall back to what streamed.
    message = final.get("message") if final else None
    if final is None and partial:
        message = {"content": partial, "sources": []}
    artifacts = (message or {}).get("artifacts") or streamed_artifacts

    uploads, notes = await _collect_uploads(api, artifacts, max_upload_bytes)
    ids = await surface.deliver(render_answer(message, error=error, notes=notes), uploads)
    for message_id in ids:
        conversations.link(message_key(message_id), thread_id, scope=scope or "")
    return Outcome(thread_id, ids, stopped=bool(final and final.get("stopped")), error=error)


async def _run_client_tool(
    api: PengyplexityClient,
    thread_id: str,
    tools: Optional[ClientTools],
    data: Dict[str, Any],
) -> None:
    """Run the call the turn is now waiting on, and send back what it found.

    Whatever goes wrong becomes the tool's result rather than an exception:
    the turn is blocked until it hears back, and an error the model can read
    beats making it wait out the server's timeout.
    """
    call_id = str(data.get("call_id") or "")
    name = str(data.get("name") or "")
    if not call_id:
        return
    if tools is None:
        result = f"Tool error: {name} is not available here."
    else:
        try:
            result = await tools.run(name, data.get("arguments") or {})
        except Exception as e:  # noqa: BLE001
            log.exception("Client tool %s failed", name)
            result = f"Tool error: {e}"
    try:
        await api.tool_result(thread_id, call_id, result)
    except ApiError as e:
        # Usually the server gave up waiting; the turn carries on without it.
        log.warning("Could not return the result of %s: %s", name, e)


async def _collect_uploads(
    api: PengyplexityClient, artifacts: List[Dict[str, Any]], max_bytes: int
) -> Tuple[List[Upload], List[str]]:
    """Download the turn's artifacts for re-upload — Discord cannot fetch
    them itself, since they sit behind the API key."""
    uploads: List[Upload] = []
    notes: List[str] = []
    seen = set()
    for artifact in artifacts:
        url = artifact.get("url")
        name = str(artifact.get("filename") or "artifact")
        if not url or url in seen:
            continue
        seen.add(url)
        if len(uploads) >= MAX_UPLOADS:
            notes.append(f"-# {name} not attached (Discord allows {MAX_UPLOADS} files per message).")
            continue
        try:
            uploads.append(Upload(name, await api.fetch_artifact(url, max_bytes)))
        except ArtifactTooLarge as e:
            notes.append(f"-# {name} is too large to attach here ({megabytes(e.size)}+).")
        except ApiError as e:
            log.warning("Could not fetch artifact %s: %s", url, e)
            notes.append(f"-# Couldn't fetch {name}.")
    return uploads, notes
