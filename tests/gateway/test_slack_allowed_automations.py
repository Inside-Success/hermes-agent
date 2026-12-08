"""Tests for the Slack ``allowed_automations`` ingress allowlist.

``allow_bots`` decides *when* automation may wake the agent (none / mentions / all);
``allowed_automations`` (``SLACK_ALLOWED_AUTOMATIONS``) independently decides *which*
automation identities may. An app posting on behalf of a person (``user`` plus ``app_id``)
is trusted by its app/bot id, never by that person's user id, and still needs that person
on the human allowlist to be authorized.
"""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


def _ensure_slack_mock():
    if "slack_bolt" in sys.modules and hasattr(sys.modules["slack_bolt"], "__file__"):
        return
    slack_bolt = MagicMock()
    slack_bolt.async_app.AsyncApp = MagicMock
    slack_bolt.adapter.socket_mode.async_handler.AsyncSocketModeHandler = MagicMock
    slack_sdk = MagicMock()
    slack_sdk.web.async_client.AsyncWebClient = MagicMock
    for name, mod in [
        ("slack_bolt", slack_bolt),
        ("slack_bolt.async_app", slack_bolt.async_app),
        ("slack_bolt.adapter", slack_bolt.adapter),
        ("slack_bolt.adapter.socket_mode", slack_bolt.adapter.socket_mode),
        ("slack_bolt.adapter.socket_mode.async_handler", slack_bolt.adapter.socket_mode.async_handler),
        ("slack_sdk", slack_sdk),
        ("slack_sdk.web", slack_sdk.web),
        ("slack_sdk.web.async_client", slack_sdk.web.async_client),
    ]:
        sys.modules.setdefault(name, mod)


_ensure_slack_mock()

import plugins.platforms.slack.adapter as _slack_mod

_slack_mod.SLACK_AVAILABLE = True

from agent import secret_scope as ss
from gateway.config import Platform, PlatformConfig
from gateway.session import SessionSource
from plugins.platforms.slack.adapter import SlackAdapter

OUR_BOT = "U0OURBOT"
TRUSTED_APP, TRUSTED_BOT = "A0TRUSTED", "B0TRUSTED"
OTHER_APP, OTHER_BOT = "A0STRANGER", "B0STRANGER"
PERSON = "U0PERSON"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for var in ("SLACK_ALLOW_BOTS", "SLACK_ALLOWED_AUTOMATIONS", "SLACK_API_HUMAN_USERS",
                "SLACK_ALLOWED_USERS", "SLACK_ALLOW_ALL_USERS", "GATEWAY_ALLOW_ALL_USERS",
                "GATEWAY_ALLOWED_USERS"):
        monkeypatch.delenv(var, raising=False)


def _adapter(**extra):
    adapter = object.__new__(SlackAdapter)
    adapter.platform = Platform.SLACK
    adapter.config = PlatformConfig(enabled=True, extra=dict(extra))
    adapter._bot_user_id = OUR_BOT
    return adapter


def _bot_post(app_id=TRUSTED_APP, bot_id=TRUSTED_BOT, mention=True, **overrides):
    event = {"type": "message", "channel": "C0CHAN", "ts": "1.0", "app_id": app_id, "bot_id": bot_id,
             "text": (f"<@{OUR_BOT}> " if mention else "") + "status update"}
    event.update(overrides)
    return event


@pytest.mark.asyncio
async def test_no_allowlist_keeps_allow_bots_behaviour():
    adapter = _adapter(allow_bots="all")
    assert await adapter._drop_bot_sender(_bot_post(app_id=OTHER_APP, bot_id=OTHER_BOT)) is False


@pytest.mark.asyncio
async def test_allowlist_drops_an_unlisted_automation():
    adapter = _adapter(allow_bots="all", allowed_automations=[TRUSTED_APP])
    assert await adapter._drop_bot_sender(_bot_post(app_id=OTHER_APP, bot_id=OTHER_BOT)) is True
    assert await adapter._drop_bot_sender(_bot_post()) is False


@pytest.mark.asyncio
async def test_allowlist_matches_by_bot_id_too():
    adapter = _adapter(allow_bots="all", allowed_automations=TRUSTED_BOT)
    assert await adapter._drop_bot_sender(_bot_post(app_id="", bot_id=TRUSTED_BOT)) is False


@pytest.mark.asyncio
async def test_app_posting_as_a_person_is_not_trusted_by_the_person_id():
    """``user`` = the installing person, plus the app's ``app_id``: listing the person must not
    trust every app acting for them."""
    adapter = _adapter(allow_bots="all", allowed_automations=PERSON)
    event = _bot_post(app_id=OTHER_APP, bot_id="", user=PERSON)
    assert await adapter._drop_bot_sender(event) is True


@pytest.mark.asyncio
async def test_bot_user_without_app_markers_falls_back_to_its_user_id():
    adapter = _adapter(allow_bots="all", allowed_automations="U0BOTUSER")
    event = _bot_post(app_id="", bot_id="", user="U0BOTUSER", user_profile={"is_bot": True})
    assert await adapter._drop_bot_sender(event) is False


@pytest.mark.asyncio
async def test_listed_app_still_needs_the_mention_under_allow_bots_mentions():
    """Production behaviour pinned: the allowlist adds a *who* check; it never waives the
    ``allow_bots: mentions`` *when* check."""
    adapter = _adapter(allow_bots="mentions", allowed_automations=f"{TRUSTED_APP} {TRUSTED_BOT}")
    assert await adapter._drop_bot_sender(_bot_post(mention=False)) is True
    assert await adapter._drop_bot_sender(_bot_post(mention=True)) is False


@pytest.mark.asyncio
async def test_allow_bots_none_still_drops_a_listed_app():
    adapter = _adapter(allowed_automations=TRUSTED_APP)
    assert await adapter._drop_bot_sender(_bot_post()) is True


@pytest.mark.asyncio
async def test_allowlist_reads_the_owning_profiles_scoped_env(monkeypatch):
    """Comma or space separated, from the profile's own ``.env`` under multiplex: the launch
    profile's ``os.environ`` never answers for a secondary profile."""
    monkeypatch.setenv("SLACK_ALLOWED_AUTOMATIONS", OTHER_APP)
    monkeypatch.setattr(ss, "_MULTIPLEX_ACTIVE", True)
    token = ss.set_secret_scope({"SLACK_ALLOWED_AUTOMATIONS": f"{TRUSTED_APP}, A0SECOND"})
    try:
        adapter = _adapter(allow_bots="all")
        assert await adapter._drop_bot_sender(_bot_post()) is False
        assert await adapter._drop_bot_sender(_bot_post(app_id="A0SECOND", bot_id="")) is False
        assert await adapter._drop_bot_sender(_bot_post(app_id=OTHER_APP, bot_id=OTHER_BOT)) is True
    finally:
        ss.reset_secret_scope(token)


def test_yaml_allowed_automations_reaches_the_adapter_extra():
    from plugins.platforms.slack.adapter import _apply_yaml_config

    bridged = _apply_yaml_config({}, {"allowed_automations": [TRUSTED_APP, TRUSTED_BOT]}) or {}
    assert bridged.get("allowed_automations") in ([TRUSTED_APP, TRUSTED_BOT], f"{TRUSTED_APP},{TRUSTED_BOT}")


# --- gateway authorization: the bot bypass covers sender-less automation only ---------------

def _runner():
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner.pairing_store = SimpleNamespace(is_approved=lambda *_a, **_kw: False)
    return runner


def _source(user_id, is_bot=True):
    return SessionSource(platform=Platform.SLACK, chat_id="C0CHAN", chat_type="group",
                         user_id=user_id, user_name="", is_bot=is_bot)


def test_sender_less_automation_is_authorized_by_allow_bots(monkeypatch):
    monkeypatch.setenv("SLACK_ALLOW_BOTS", "mentions")
    assert _runner()._is_user_authorized(_source(None)) is True


def test_app_posting_as_a_person_still_needs_that_person_allowlisted(monkeypatch):
    monkeypatch.setenv("SLACK_ALLOW_BOTS", "mentions")
    monkeypatch.setenv("SLACK_ALLOWED_USERS", "U0SOMEONEELSE")
    assert _runner()._is_user_authorized(_source(PERSON)) is False
    monkeypatch.setenv("SLACK_ALLOWED_USERS", PERSON)
    assert _runner()._is_user_authorized(_source(PERSON)) is True
