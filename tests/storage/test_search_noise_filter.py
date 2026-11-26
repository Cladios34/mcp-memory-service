"""General-search noise filter (perso fork, 2026-11-26).

Continuation chunks of mistake notes and very short texts are sentence fragments
that score close to any query with multilingual-e5. The two public entry points of
the general search (the ``memory_search`` MCP tool and REST ``/api/search``) hide
them; ``search_memories``, ``retrieve()`` and mistake_note_search are untouched.
"""

import pytest

from mcp_memory_service.models.memory import Memory, MemoryQueryResult
from mcp_memory_service.server.handlers.memory import _retrieve_search_results
from mcp_memory_service.storage.base import (
    drop_search_noise,
    is_search_noise,
    search_noise_fetch_limit,
    search_noise_filter_config,
)

LONG = "Une note complète, assez longue pour porter un sens à elle seule. " * 4
SHORT_TEXT = "ne rattrape PAS les vieux écarts."


def _memory(name, content=LONG, tags=None, metadata=None, memory_type="note"):
    return Memory(
        content=content,
        content_hash=name,
        tags=tags or [],
        memory_type=memory_type,
        metadata=metadata or {},
    )


NOTE = _memory("note")
MISTAKE_HEAD = _memory("head", tags=["mistake-note"], metadata={"chunk_index": 0, "total_chunks": 2}, memory_type="mistake")
MISTAKE_TAIL = _memory("tail", tags=["mistake-note"], metadata={"chunk_index": 1, "total_chunks": 2}, memory_type="mistake")
MISTAKE_SINGLE = _memory("single", tags=["mistake-note"], memory_type="mistake")
SHORT = _memory("short", content=SHORT_TEXT)
NOTE_TAIL = _memory("note-tail", metadata={"chunk_index": 2, "total_chunks": 3})


@pytest.fixture(autouse=True)
def _production_settings(monkeypatch):
    """The values set on the production machines."""
    monkeypatch.delenv("MCP_SEARCH_HIDE_MISTAKE_CONTINUATIONS", raising=False)
    monkeypatch.setenv("MCP_SEARCH_MIN_CONTENT_CHARS", "150")
    # The rerank stage would inflate the pool on its own: keep it out of these tests.
    monkeypatch.delenv("MCP_RERANK_ENABLED", raising=False)
    monkeypatch.delenv("MCP_MEMORY_SEARCH_DEFAULT_MODE", raising=False)


def test_config_defaults_and_overrides(monkeypatch):
    assert search_noise_filter_config() == (True, 150)
    monkeypatch.delenv("MCP_SEARCH_MIN_CONTENT_CHARS")
    assert search_noise_filter_config() == (True, 0)
    monkeypatch.setenv("MCP_SEARCH_HIDE_MISTAKE_CONTINUATIONS", "false")
    monkeypatch.setenv("MCP_SEARCH_MIN_CONTENT_CHARS", "not-a-number")
    assert search_noise_filter_config() == (False, 0)


def test_explicit_mistake_tag_disables_both_filters():
    assert search_noise_filter_config(["mistake-note"]) == (False, 0)
    assert search_noise_filter_config(["other"]) == (True, 150)


def test_is_search_noise_on_objects_and_dicts():
    for as_dict in (False, True):
        item = (lambda m: m.to_dict()) if as_dict else (lambda m: m)
        assert is_search_noise(item(MISTAKE_TAIL), True, 0)
        assert not is_search_noise(item(MISTAKE_HEAD), True, 0)
        assert not is_search_noise(item(MISTAKE_SINGLE), True, 0)
        assert not is_search_noise(item(MISTAKE_TAIL), False, 0)
        # A continuation chunk of an ordinary long note is real content: kept.
        assert not is_search_noise(item(NOTE_TAIL), True, 0)
        assert is_search_noise(item(SHORT), True, 150)
        assert not is_search_noise(item(SHORT), True, 0)
    # Missing or unreadable fields never hide a note.
    assert not is_search_noise({"content": LONG, "tags": None, "metadata": None}, True, 150)
    assert not is_search_noise({"content": LONG, "tags": ["mistake-note"], "metadata": {"chunk_index": "x"}}, True, 150)
    # Both dictionary shapes: nested metadata (REST models) and flattened (Memory.to_dict()).
    assert is_search_noise({"content": LONG, "tags": ["mistake-note"], "metadata": {"chunk_index": 1}}, True, 0)
    assert is_search_noise({"content": LONG, "tags": ["mistake-note"], "chunk_index": 2}, True, 0)
    assert "metadata" not in MISTAKE_TAIL.to_dict() and MISTAKE_TAIL.to_dict()["chunk_index"] == 1


def test_fetch_limit_and_order():
    assert search_noise_fetch_limit(10, False, 0) == 10
    assert search_noise_fetch_limit(10, True, 0) == 100
    assert search_noise_fetch_limit(3, True, 0) == 93
    assert search_noise_fetch_limit(100, True, 150) == 500
    assert search_noise_fetch_limit(800, True, 150) == 800
    results = [
        MemoryQueryResult(memory=m, relevance_score=s, debug_info=None)
        for m, s in ((MISTAKE_TAIL, 0.93), (NOTE, 0.92), (SHORT, 0.91), (MISTAKE_HEAD, 0.9))
    ]
    assert [r.memory.content_hash for r in drop_search_noise(results, True, 150)] == ["note", "head"]
    assert drop_search_noise(results, False, 0) is results


class _FakeStorage:
    """Stands for any backend: returns the pool cut to the requested limit."""

    def __init__(self, pool):
        self._pool = pool
        self.calls = []

    async def search_memories(self, **kwargs):
        self.calls.append(kwargs)
        memories = [dict(m) for m in self._pool[: kwargs["limit"]]]
        return {"memories": memories, "total": len(memories), "query": kwargs.get("query"), "mode": kwargs.get("mode")}


def _pool():
    # Three fragments outrank the two real notes, as measured on the live base.
    tail2 = _memory("tail2", tags=["mistake-note"], metadata={"chunk_index": 2}, memory_type="mistake")
    scored = ((MISTAKE_TAIL, 0.927), (SHORT, 0.924), (tail2, 0.923), (NOTE, 0.920), (MISTAKE_HEAD, 0.919))
    return [dict(m.to_dict(), similarity_score=s) for m, s in scored]


async def _search(arguments):
    storage = _FakeStorage(_pool())
    result, _fallback = await _retrieve_search_results(storage, arguments, lambda tags: tags)
    return [m["content_hash"] for m in result["memories"]], result["total"], storage.calls[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["semantic", "hybrid", "ranked"])
async def test_memory_search_hides_noise_and_refills(mode):
    hashes, total, call = await _search({"query": "question reformulée", "mode": mode, "limit": 2})
    assert hashes == ["note", "head"]
    assert total == 2
    assert call["limit"] == 92  # deeper pool, so the two real notes are reached


@pytest.mark.asyncio
async def test_memory_search_default_mode_is_filtered():
    hashes, _total, call = await _search({"query": "question reformulée", "limit": 1})
    assert hashes == ["note"]
    assert call["limit"] == 91


@pytest.mark.asyncio
async def test_exact_mode_is_untouched():
    hashes, _total, call = await _search({"query": "extrait", "mode": "exact", "limit": 2})
    assert hashes == ["tail", "short"]
    assert call["limit"] == 2


@pytest.mark.asyncio
async def test_listing_without_query_is_untouched():
    hashes, _total, call = await _search({"time_expr": "last week", "limit": 2})
    assert hashes == ["tail", "short"]
    assert call["limit"] == 2


@pytest.mark.asyncio
async def test_explicit_mistake_tag_keeps_raw_chunks():
    hashes, _total, call = await _search({"query": "question", "limit": 3, "tags": ["mistake-note"]})
    assert hashes == ["tail", "short", "tail2"]
    assert call["limit"] == 3


@pytest.mark.asyncio
async def test_disabled_by_environment(monkeypatch):
    monkeypatch.setenv("MCP_SEARCH_HIDE_MISTAKE_CONTINUATIONS", "false")
    monkeypatch.setenv("MCP_SEARCH_MIN_CONTENT_CHARS", "0")
    hashes, _total, call = await _search({"query": "question reformulée", "limit": 2})
    assert hashes == ["tail", "short"]
    assert call["limit"] == 2



@pytest.mark.asyncio
async def test_default_mode_from_environment(monkeypatch):
    monkeypatch.setenv("MCP_MEMORY_SEARCH_DEFAULT_MODE", "hybrid")
    # No mode named: the configured default applies, with the noise filter.
    hashes, _total, call = await _search({"query": "question reformulée", "limit": 2})
    assert call["mode"] == "hybrid"
    assert hashes == ["note", "head"]
    # An explicit mode is never changed.
    _hashes, _total, call = await _search({"query": "question", "mode": "semantic", "limit": 2})
    assert call["mode"] == "semantic"
    _hashes, _total, call = await _search({"query": "extrait", "mode": "exact", "limit": 2})
    assert call["mode"] == "exact"
    # A listing without a query keeps the upstream default.
    _hashes, _total, call = await _search({"time_expr": "last week", "limit": 2})
    assert call["mode"] == "semantic"


@pytest.mark.asyncio
async def test_invalid_default_mode_is_ignored(monkeypatch):
    monkeypatch.setenv("MCP_MEMORY_SEARCH_DEFAULT_MODE", "exact")
    _hashes, _total, call = await _search({"query": "question", "limit": 2})
    assert call["mode"] == "semantic"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extra",
    [{"tags": ["projet"]}, {"time_expr": "last week"}, {"after": "2026-11-01"}, {"before": "2026-11-30"}, {"quality_boost": 0.1}],
)
async def test_default_mode_skips_filtered_searches(monkeypatch, extra):
    """Hybrid post-filters tags and dates and has no quality rerank: such searches stay semantic."""
    monkeypatch.setenv("MCP_MEMORY_SEARCH_DEFAULT_MODE", "hybrid")
    _hashes, _total, call = await _search({"query": "question", "limit": 2, **extra})
    assert call["mode"] == "semantic"


class _SparseStorage:
    """Primary search finds nothing; the exact and tag fallbacks each find a fragment."""

    async def search_memories(self, **kwargs):
        if kwargs.get("mode") == "exact":
            memories = [dict(SHORT.to_dict()), dict(MISTAKE_TAIL.to_dict())]
        elif kwargs.get("tags") and not kwargs.get("query"):
            memories = [dict(_memory("tagged-short", content=SHORT_TEXT, tags=["question"]).to_dict())]
        else:
            memories = []
        return {"memories": memories, "total": len(memories), "query": kwargs.get("query"), "mode": kwargs.get("mode")}


@pytest.mark.asyncio
async def test_exact_fallback_stays_raw_and_tag_fallback_is_filtered():
    result, fallback_used = await _retrieve_search_results(
        _SparseStorage(), {"query": "question", "limit": 5, "fallback": True}, lambda tags: tags
    )
    assert fallback_used is True
    methods = {m["content_hash"]: m.get("match_method") for m in result["memories"]}
    # An excerpt found by the exact fallback may be a short text or a continuation chunk.
    assert methods.get("short") == "exact_fallback"
    assert methods.get("tail") == "exact_fallback"
    # A tag-fallback hit is a general result: the noise filter applies to it.
    assert "tagged-short" not in methods

