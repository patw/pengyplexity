"""Tools an API client runs itself, on the agent's behalf.

The agent's own tools all run here, on the server. Some things only the
*client* can do: the Discord bot can read its Discord server, and the server
holds no Discord credentials at all. So an API turn may bring tools of its own
(``client_tools`` on ``POST /threads/<id>/messages``), and when the model calls
one the turn pauses:

1. the agent opens a pending call and yields it, which goes out on the turn's
   SSE stream as a ``client_tool_call`` event carrying a server-chosen
   ``call_id``;
2. the client runs the tool and POSTs the result to
   ``/threads/<id>/tool_results/<call_id>`` — a *different* request, on a
   different server thread;
3. that request hands the result to the waiting turn, which feeds it to the
   model like any other tool result.

Two pieces, mirroring :mod:`.cancel`:

* :class:`PendingCalls` — the app-wide registry the result request looks the
  call up in, keyed by owner as well as thread so one user can never answer
  another's call, even with a guessed id.
* :class:`ClientToolSession` — one turn's client tools: their schemas, and
  the open/wait cycle for each call.

The call id is the server's own rather than the model's: some backends send
empty or repeating tool-call ids, and this one is a capability — knowing it is
what lets a request answer the call.

A wait always ends: when the result arrives, when the turn is stopped, or
after the timeout — so a client that crashes mid-call costs the turn one
timeout, not a hung thread.
"""

from __future__ import annotations

import re
import secrets
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

DEFAULT_TIMEOUT = 60.0
MAX_CLIENT_TOOLS = 8
MAX_DESCRIPTION_CHARS = 4_000
# How often a waiting turn looks up from the result to check for Stop.
_POLL_SECONDS = 0.25

_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]{0,63}$")


class InvalidClientTools(ValueError):
    """``client_tools`` is malformed; the message says what to fix."""


def parse_client_tools(raw: Any, reserved: Iterable[str]) -> List[Dict[str, Any]]:
    """Validate a request's ``client_tools`` and return them as OpenAI-style
    function schemas (``{"type": "function", "function": {...}}``).

    Each entry may be that full shape or just its inner ``function`` object.
    *reserved* is the server's own tool names: a client tool may not shadow
    one, or a client could swap in its own ``read_file``.
    """
    if not isinstance(raw, list):
        raise InvalidClientTools("'client_tools' must be a list of tool definitions.")
    if len(raw) > MAX_CLIENT_TOOLS:
        raise InvalidClientTools(f"'client_tools' may hold at most {MAX_CLIENT_TOOLS} tools.")
    reserved = set(reserved)
    seen: Set[str] = set()
    schemas: List[Dict[str, Any]] = []
    for entry in raw:
        fn = entry.get("function") if isinstance(entry, dict) and "function" in entry else entry
        if not isinstance(fn, dict):
            raise InvalidClientTools("Each client tool must be an object with a 'name'.")
        name = fn.get("name")
        if not isinstance(name, str) or not _NAME_RE.match(name):
            raise InvalidClientTools(
                f"Client tool name {name!r} must be 1-64 letters, digits, '_' or '-'."
            )
        if name in reserved:
            raise InvalidClientTools(f"Client tool '{name}' has the name of a built-in tool.")
        if name in seen:
            raise InvalidClientTools(f"Client tool '{name}' is defined twice.")
        seen.add(name)
        description = fn.get("description", "")
        if not isinstance(description, str) or len(description) > MAX_DESCRIPTION_CHARS:
            raise InvalidClientTools(
                f"Client tool '{name}': 'description' must be a string of at most "
                f"{MAX_DESCRIPTION_CHARS} characters."
            )
        parameters = fn.get("parameters", {"type": "object", "properties": {}})
        if not isinstance(parameters, dict):
            raise InvalidClientTools(f"Client tool '{name}': 'parameters' must be a JSON Schema object.")
        schemas.append({
            "type": "function",
            "function": {"name": name, "description": description, "parameters": parameters},
        })
    return schemas


@dataclass
class _Slot:
    event: threading.Event = field(default_factory=threading.Event)
    result: Optional[str] = None


class PendingCalls:
    """Every client tool call some turn is waiting on, app-wide."""

    def __init__(self) -> None:
        self._slots: Dict[Tuple[str, str, str], _Slot] = {}
        self._lock = threading.Lock()

    def open(self, owner: str, thread_id: str) -> str:
        """Register a new call and return its id."""
        call_id = "ct_" + secrets.token_urlsafe(12)
        with self._lock:
            self._slots[(owner, thread_id, call_id)] = _Slot()
        return call_id

    def resolve(self, owner: str, thread_id: str, call_id: str, result: str) -> bool:
        """Hand *result* to the turn waiting on this call. False if no turn is
        (an unknown id, one already answered, or one that timed out)."""
        with self._lock:
            slot = self._slots.get((owner, thread_id, call_id))
            if slot is None or slot.event.is_set():
                return False
            slot.result = result
            slot.event.set()
        return True

    def wait(
        self,
        owner: str,
        thread_id: str,
        call_id: str,
        timeout: float,
        cancel=None,
    ) -> Optional[str]:
        """Block until the call is answered; None on timeout or Stop.

        The call is closed however the wait ends, so a late answer is refused
        rather than parked forever.
        """
        key = (owner, thread_id, call_id)
        with self._lock:
            slot = self._slots.get(key)
        if slot is None:
            return None
        remaining = timeout
        try:
            while remaining > 0:
                if cancel is not None and cancel.cancelled:
                    return None
                step = min(_POLL_SECONDS, remaining)
                if slot.event.wait(step):
                    return slot.result
                remaining -= step
            return None
        finally:
            self.close(owner, thread_id, call_id)

    def close(self, owner: str, thread_id: str, call_id: str) -> None:
        with self._lock:
            self._slots.pop((owner, thread_id, call_id), None)

    def __len__(self) -> int:
        with self._lock:
            return len(self._slots)


class ClientToolSession:
    """One turn's client tools.

    The agent asks :meth:`handles` whether a call is the client's, and if so
    :meth:`open` → yield the event → :meth:`wait`. :meth:`close` runs when the
    turn ends, for a call the client hung up on before it could be waited on.
    """

    def __init__(
        self,
        pending: PendingCalls,
        owner: str,
        thread_id: str,
        schemas: List[Dict[str, Any]],
        timeout: float = DEFAULT_TIMEOUT,
        cancel=None,
        max_chars: int = 0,
    ) -> None:
        self.pending = pending
        self.owner = owner
        self.thread_id = thread_id
        self.schemas = schemas
        self.names = {s["function"]["name"] for s in schemas}
        self.timeout = timeout
        self.cancel = cancel
        # The same cap the server's own tools' output gets.
        self.max_chars = max_chars
        self._open: Set[str] = set()

    def handles(self, name: str) -> bool:
        return name in self.names

    def open(self) -> str:
        call_id = self.pending.open(self.owner, self.thread_id)
        self._open.add(call_id)
        return call_id

    def wait(self, call_id: str) -> str:
        """The client's result for *call_id*, as the tool result the model sees."""
        result = self.pending.wait(
            self.owner, self.thread_id, call_id, self.timeout, cancel=self.cancel
        )
        self._open.discard(call_id)
        if result is None:
            if self.cancel is not None and self.cancel.cancelled:
                return "Stopped at the user's request."
            return f"Tool error: the client did not return a result within {self.timeout:g}s."
        if self.max_chars and len(result) > self.max_chars:
            from .toolexec import _snip

            result = _snip(result, self.max_chars)
        return result

    def close(self) -> None:
        for call_id in list(self._open):
            self.pending.close(self.owner, self.thread_id, call_id)
        self._open.clear()
