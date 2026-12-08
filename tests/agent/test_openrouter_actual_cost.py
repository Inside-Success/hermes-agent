"""OpenRouter reports the billed cost of every call in ``usage.cost`` (credits, 1 credit = 1 USD). That figure
is the invoice, not an estimate: the OpenRouter profile turns it into an ``actual`` cost, and the per-call
usage delta carries it as ``actual_cost_usd`` so the session row holds the billed spend beside the estimate.
A missing or malformed figure falls back to the price-table estimate."""
import math
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from openai.types.completion_usage import CompletionUsage

from agent.usage_pricing import estimate_usage_cost, normalize_usage
from providers import get_provider_profile

_MODEL = "anthropic/claude-sonnet-4.6"


def _usage(**extra):
    return CompletionUsage(prompt_tokens=1000, completion_tokens=50, total_tokens=1050, **extra)


def test_the_billed_cost_is_an_actual_cost():
    result = get_provider_profile("openrouter").get_usage_cost(_MODEL, normalize_usage(_usage(cost=0.0123)))
    assert result is not None
    assert (result.amount_usd, result.status, result.source) == (Decimal("0.0123"), "actual", "provider_cost_api")
    assert estimate_usage_cost(_MODEL, normalize_usage(_usage(cost=0.0123)), provider="openrouter").status == "actual"


def test_a_zero_cost_is_still_billed():
    result = get_provider_profile("openrouter").get_usage_cost(_MODEL, normalize_usage(_usage(cost=0)))
    assert (result.amount_usd, result.status) == (Decimal(0), "actual")


@pytest.mark.parametrize("bad", [None, True, "0.01", -0.5, math.nan, math.inf])
def test_a_missing_or_malformed_cost_falls_back_to_the_estimate(bad):
    usage = normalize_usage(_usage() if bad is None else _usage(cost=bad))
    assert get_provider_profile("openrouter").get_usage_cost(_MODEL, usage) is None
    assert estimate_usage_cost(_MODEL, usage, provider="openrouter").status != "actual"


def _agent(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from run_agent import AIAgent
    return AIAgent(api_key="k", base_url="https://openrouter.ai/api/v1", provider="openrouter",
                   api_mode="chat_completions", model=_MODEL, session_id="t", platform="cli",
                   quiet_mode=True, skip_context_files=True, skip_memory=True, save_trajectories=False,
                   enabled_toolsets=["file"])


def _queued(agent, usage):
    from agent import turn_usage
    agent._session_db, agent._session_db_created = MagicMock(), True
    turn_usage.record_response_usage(agent, SimpleNamespace(usage=usage, id=None, model=_MODEL),
                                     messages=[{"role": "user", "content": "hi"}], api_call_count=1,
                                     api_duration=0.2, compression_attempts=0, max_compression_attempts=3)
    _, kwargs = agent._session_db.queue_token_counts.call_args
    return kwargs


def test_the_per_call_delta_carries_the_billed_cost(tmp_path, monkeypatch):
    a = _agent(tmp_path, monkeypatch)
    try:
        billed = _queued(a, _usage(cost=0.0123))
        estimated = _queued(a, _usage())
    finally:
        a._session_db = None
        a.close()
    assert billed["actual_cost_usd"] == pytest.approx(0.0123)
    assert billed["estimated_cost_usd"] == pytest.approx(0.0123)
    assert (billed["cost_status"], billed["cost_source"]) == ("actual", "provider_cost_api")
    assert estimated.get("actual_cost_usd") is None
    assert estimated["cost_status"] != "actual"


def test_the_billed_cost_is_stored_on_the_session_and_its_model_row(tmp_path, monkeypatch):
    from agent import turn_usage
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session

    a = _agent(tmp_path, monkeypatch)
    db = open_persistence(profile_scope(home=tmp_path), eager=True)
    try:
        seed_session(db, "t", "cli")
        a._session_db, a.persistence, a._session_db_created = db, db, True
        for cost in (0.0123, 0.0002):
            turn_usage.record_response_usage(a, SimpleNamespace(usage=_usage(cost=cost), id=None, model=_MODEL),
                                             messages=[{"role": "user", "content": "hi"}], api_call_count=1,
                                             api_duration=0.2, compression_attempts=0, max_compression_attempts=3)
        db.usage.flush_usage()
        (session,) = [s for s in db.usage_analytics.insight_sessions(started_since=0) if s["id"] == "t"]
        (model_row,) = [r for r in db.usage_analytics.insight_model_usage(started_since=0) if r["session_id"] == "t"]
    finally:
        a._session_db = a.persistence = None
        a.close()
        db.close()
    assert session["actual_cost_usd"] == pytest.approx(0.0125)
    assert session["estimated_cost_usd"] == pytest.approx(0.0125)
    assert (session["cost_status"], session["cost_source"]) == ("actual", "provider_cost_api")
    assert model_row["actual_cost_usd"] == pytest.approx(0.0125)
