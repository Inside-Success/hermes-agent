"""Which Slack automations may reach ingress: ``extra.allowed_automations`` / ``SLACK_ALLOWED_AUTOMATIONS``.

``allow_bots`` decides *when* automation may wake the agent; this optional allowlist decides *which*
automation identities may. Empty = every automation ``allow_bots`` admits (the historical behaviour).
"""
from gateway.platforms._shared import extra_or_secret


def allowed_automations(extra: dict) -> frozenset:
    """App, bot or bot-user ids from the owning profile's env, else its YAML (comma or space separated)."""
    raw = extra_or_secret(extra, "allowed_automations", "SLACK_ALLOWED_AUTOMATIONS", "")
    values = raw if isinstance(raw, (list, tuple, set, frozenset)) else str(raw or "").replace(",", " ").split()
    return frozenset(s for v in values if (s := str(v).strip()))


def automation_sender_ids(event: dict) -> frozenset:
    """Stable identities a bot-authored event asserts. App/bot ids win: an app posting with a person's
    user token carries that person's ``user``, and trusting it would trust every app acting for them.
    The user id is the fallback only for bot users delivered without app/bot markers."""
    app_ids = frozenset(s for key in ("app_id", "bot_id") if (s := str(event.get(key) or "").strip()))
    if app_ids:
        return app_ids
    user_id = str(event.get("user") or "").strip()
    return frozenset({user_id}) if user_id else frozenset()


def automation_admitted(extra: dict, event: dict) -> bool:
    """False when an allowlist is configured and none of the bot event's identities is on it."""
    allowed = allowed_automations(extra)
    return not allowed or bool(automation_sender_ids(event) & allowed)
