"""Slack Socket Mode reconnect hardening: a wedged socket is caught after two silent ping intervals (not
four), a storm of reconnects (more than five in a minute) backs off exponentially instead of rebuilding
the socket again, a failed rebuild backs off too, and the watchdog polls with jitter so several gateway
profiles never restart in lockstep. The backoff wait happens outside the reconnect lock, so a gateway
drain (``stop_inbound``) is never held up behind it. Clock, randomness and sleep are injected."""

import time
from unittest.mock import AsyncMock, MagicMock

import pytest

from tests.gateway import test_slack_socket_reconnect_heal as _heal  # installs the slack mocks first
from plugins.platforms.slack.adapter_socket_lifecycle import SocketReconnectPolicy


@pytest.fixture()
def adapter():
    a = _heal.SlackAdapter(_heal.PlatformConfig(enabled=True, token="xoxb-fake-token"))
    a._app, a._app_token, a._proxy_url, a._running = MagicMock(), "xapp-fake", None, True
    return a


class _Clock:
    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now


def _policy(clock=None, rng=None):
    return SocketReconnectPolicy(clock=clock or _Clock(), rng=rng or MagicMock(uniform=lambda a, b: 0.0))


def test_a_socket_silent_for_two_ping_intervals_is_stale(adapter):
    client = MagicMock(ping_interval=30)
    adapter._handler = MagicMock(client=client)
    client.last_ping_pong_time = time.time() - 61
    assert adapter._socket_ping_pong_stale()
    client.last_ping_pong_time = time.time() - 50
    assert not adapter._socket_ping_pong_stale()


def test_the_watchdog_poll_is_jittered_by_two_seconds_on_fifteen():
    assert _policy(rng=MagicMock(uniform=lambda a, b: a)).jittered(15.0) == pytest.approx(13.0)
    assert _policy(rng=MagicMock(uniform=lambda a, b: b)).jittered(15.0) == pytest.approx(17.0)
    assert 0 < _policy(rng=MagicMock(uniform=lambda a, b: a)).jittered(0.01) < 0.01


def test_more_than_five_reconnects_in_a_minute_back_off_exponentially():
    clock = _Clock()
    policy = _policy(clock)
    for _ in range(6):
        assert policy.admit() is None
        clock.now += 1
    assert policy.admit() == 2.0  # the breaker trips: no rebuild, wait instead
    for _ in range(6):
        assert policy.admit() is None
    assert policy.admit() == 4.0
    assert policy.total_attempts == 12


def test_reconnects_older_than_the_window_do_not_count():
    clock = _Clock()
    policy = _policy(clock)
    for _ in range(6):
        assert policy.admit() is None
    clock.now += 61
    assert policy.admit() is None


def test_a_failed_rebuild_backs_off_up_to_five_minutes_and_a_success_resets():
    policy = _policy()
    delays = [policy.failed() for _ in range(10)]
    assert delays[:4] == [2.0, 4.0, 8.0, 16.0]
    assert max(delays) == 300.0
    policy.succeeded()
    assert policy.failed() == 2.0


def test_recovery_closes_the_rebuild_cycle(caplog):
    clock = _Clock()
    policy = _policy(clock)
    policy.admit()
    clock.now += 5
    policy.admit()
    with caplog.at_level("INFO"):
        policy.healthy()
        policy.healthy()
    cycles = [r.getMessage() for r in caplog.records if "rebuild cycle" in r.getMessage()]
    assert cycles == ["[Slack] Socket rebuild cycle completed: 2 attempts in 5.0s"]


@pytest.mark.asyncio
async def test_a_tripped_breaker_waits_outside_the_lock_without_rebuilding(adapter):
    clock = _Clock()
    adapter._socket_reconnect_policy = _policy(clock)
    adapter._stop_socket_mode_handler = AsyncMock()
    adapter._start_socket_mode_handler = MagicMock()
    held_during_sleep: list[bool] = []

    async def _sleep(delay):
        held_during_sleep.append(adapter._socket_reconnect_lock.locked())

    adapter._socket_backoff_sleep = _sleep
    for _ in range(6):
        await adapter._restart_socket_mode("ping/pong stale")
    assert adapter._start_socket_mode_handler.call_count == 6
    await adapter._restart_socket_mode("ping/pong stale")
    assert adapter._start_socket_mode_handler.call_count == 6
    assert held_during_sleep == [False]


@pytest.mark.asyncio
async def test_a_failed_rebuild_waits_outside_the_lock(adapter):
    adapter._socket_reconnect_policy = _policy()
    adapter._stop_socket_mode_handler = AsyncMock()
    adapter._start_socket_mode_handler = MagicMock(side_effect=RuntimeError("rate limited"))
    slept: list[tuple[float, bool]] = []

    async def _sleep(delay):
        slept.append((delay, adapter._socket_reconnect_lock.locked()))

    adapter._socket_backoff_sleep = _sleep
    await adapter._restart_socket_mode("socket task stopped")
    await adapter._restart_socket_mode("socket task stopped")
    assert slept == [(2.0, False), (4.0, False)]
