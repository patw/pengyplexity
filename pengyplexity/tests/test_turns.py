"""A turn that produces nothing must be visible, not silent.

Regression cover for the 2026-11-26 incident (memory 0b694bca): a model round-trip returned
no content, persist_answer stored an empty assistant message, and the failure was invisible
in the journal, the web UI and the Discord bot. See also memory ff4f1c1f for the September
occurrence of the same class.
"""
from __future__ import annotations

import logging

from pengyplexity.core.agent import CAPPED_NOTE
from pengyplexity.turns import NO_ANSWER_NOTE, persist_answer


class FakeStore:
    def __init__(self) -> None:
        self.calls = []

    def append_message(self, thread_id, role, content, **kwargs) -> None:
        self.calls.append({"thread_id": thread_id, "role": role, "content": content, **kwargs})


class FakeAgent:
    def __init__(self, finish_reason=None, sources=None, iterations=0) -> None:
        self._last_finish_reason = finish_reason
        self._last_sources = sources or []
        self._last_iterations = iterations


def test_blank_answer_is_replaced_with_a_visible_note(caplog):
    """An empty turn stores an explanation, and says so in the log."""
    store, agent = FakeStore(), FakeAgent(finish_reason="length")
    with caplog.at_level(logging.WARNING):
        persist_answer(store, "t1", agent, [], None)

    assert len(store.calls) == 1
    stored = store.calls[0]["content"]
    assert stored == NO_ANSWER_NOTE
    assert stored.strip(), "stored content must never be blank"
    assert "finish_reason=length" in caplog.text


def test_blank_answer_without_a_finish_reason_still_notes_it(caplog):
    store, agent = FakeStore(), FakeAgent(finish_reason=None)
    with caplog.at_level(logging.WARNING):
        persist_answer(store, "t2", agent, [], None)
    assert store.calls[0]["content"] == NO_ANSWER_NOTE


def test_a_real_answer_is_stored_unchanged():
    """No regression for the normal path: content is persisted verbatim."""
    store = FakeStore()
    persist_answer(store, "t3", FakeAgent(sources=[{"title": "S"}]), ["Hello ", "world"], None)
    assert store.calls[0]["content"] == "Hello world"
    assert store.calls[0]["sources"] == [{"title": "S"}]


def test_stopped_turn_with_no_text_stores_the_stop_note():
    """Unchanged behaviour: a stop with nothing produced stores the visible stop marker,
    never a blank bubble."""

    class Cancelled:
        cancelled = True

    store = FakeStore()
    persist_answer(store, "t4", FakeAgent(), [], Cancelled())
    assert store.calls[0]["content"] == "_[Stopped]_"


def test_round_trip_count_is_stored_and_logged(caplog):
    """A turn records how much of the cap it used, and the journal says so.

    Without this, a saturated turn is only visible as a placeholder string and
    "is the cap the right number?" cannot be answered from the store.
    """
    store = FakeStore()
    with caplog.at_level(logging.INFO):
        persist_answer(store, "t9", FakeAgent(iterations=11), ["Partial answer"], None)

    assert store.calls[0]["iterations"] == 11
    assert "iterations=11" in caplog.text
    assert "capped=False" in caplog.text


def test_a_capped_turn_is_logged_as_capped(caplog):
    store = FakeStore()
    with caplog.at_level(logging.INFO):
        persist_answer(store, "t10", FakeAgent(iterations=12),
                       ["Some work\n\n", CAPPED_NOTE], None)

    assert store.calls[0]["iterations"] == 12
    assert "capped=True" in caplog.text
