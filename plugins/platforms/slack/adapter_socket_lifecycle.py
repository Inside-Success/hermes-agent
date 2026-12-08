"""Socket Mode lifecycle pieces of ``SlackAdapter``: watchdog cancel, the drain-time inbound stop, and the
reconnect policy (storm breaker, exponential backoff, watchdog jitter)."""

import asyncio
import logging
import random
import time
from typing import Any, Awaitable, Callable, Optional

logger = logging.getLogger("plugins.platforms.slack.adapter")


class SocketReconnectPolicy:
    """When a Socket Mode rebuild may run. More than ``limit`` rebuilds inside ``window_s`` trips the
    breaker: that rebuild is skipped and the caller waits ``base_s * 2**level`` (capped at ``max_s``), as
    it does after a failed rebuild. A successful rebuild resets the level. ``clock`` and ``rng`` are
    injected so the policy is testable without waiting."""

    def __init__(self, *, clock: Callable[[], float] = time.monotonic, rng: random.Random | None = None,
                 window_s: float = 60.0, limit: int = 5, base_s: float = 2.0, max_s: float = 300.0) -> None:
        self._clock, self._rng = clock, rng or random.Random()
        self._window_s, self._limit, self._base_s, self._max_s = window_s, limit, base_s, max_s
        self._attempts: list[float] = []
        self._level = 0
        self._cycle_start: Optional[float] = None
        self.total_attempts = 0

    def jittered(self, interval_s: float) -> float:
        """The watchdog poll, spread by +/- 2/15 of itself (2 s on the default 15 s), so profiles that
        restarted together do not keep polling and reconnecting together."""
        return interval_s + self._rng.uniform(-1.0, 1.0) * interval_s * 2 / 15

    def _backoff(self) -> float:
        delay = min(self._base_s * 2 ** self._level, self._max_s)
        self._level = min(self._level + 1, 8)
        return delay

    def admit(self) -> Optional[float]:
        """None: rebuild now (the attempt is counted). A number: the breaker tripped; wait that long."""
        now = self._clock()
        self._attempts = [ts for ts in self._attempts if now - ts < self._window_s]
        if len(self._attempts) > self._limit:
            logger.error("[Slack] Socket Mode reconnect storm: %d reconnects in %.0fs; backing off",
                         len(self._attempts), self._window_s)
            self._attempts.clear()
            return self._backoff()
        self._attempts.append(now)
        self.total_attempts += 1
        if self._cycle_start is None:
            self._cycle_start = now
        return None

    def failed(self) -> float:
        return self._backoff()

    def succeeded(self) -> None:
        self._level = 0

    def healthy(self) -> None:
        """The watchdog saw a healthy socket: close an open rebuild cycle with one log line."""
        if self._cycle_start is None:
            return
        logger.info("[Slack] Socket rebuild cycle completed: %d attempts in %.1fs",
                    len(self._attempts), self._clock() - self._cycle_start)
        self._cycle_start = None
        self._attempts.clear()


class SlackSocketLifecycleMixin:
    # Declared for the type checker; SlackAdapter supplies them.
    _running: bool
    _app: Any
    _app_token: Optional[str]
    _socket_reconnect_lock: asyncio.Lock
    _stop_socket_mode_handler: Callable[[], Awaitable[None]]
    _start_socket_mode_handler: Callable[[], None]
    _socket_backoff_sleep = staticmethod(asyncio.sleep)

    def _reconnect_policy(self) -> SocketReconnectPolicy:
        policy = getattr(self, "_socket_reconnect_policy", None)
        if policy is None:
            policy = self._socket_reconnect_policy = SocketReconnectPolicy()
        return policy

    async def _restart_socket_mode(self, reason: str) -> None:
        """Reconnect Socket Mode without rebuilding adapter state. A backoff (storm breaker or failed
        rebuild) is waited out after the reconnect lock is released, so ``stop_inbound`` never waits on it."""
        if not self._running:
            return
        delay: Optional[float] = None
        async with self._socket_reconnect_lock:
            if not self._running or not self._app or not self._app_token:
                return
            policy = self._reconnect_policy()
            delay = policy.admit()
            if delay is None:
                logger.warning("[Slack] Socket Mode unhealthy (%s); reconnecting", reason)
                await self._stop_socket_mode_handler()
                try:
                    self._start_socket_mode_handler()
                    policy.succeeded()
                except Exception as exc:  # pragma: no cover - defensive logging
                    logger.error("[Slack] Socket Mode reconnect failed: %s", exc, exc_info=True)
                    delay = policy.failed()
        if delay:
            logger.warning("[Slack] Socket Mode reconnect backing off %.1fs", delay)
            await self._socket_backoff_sleep(delay)

    async def _cancel_socket_watchdog(self, failure_msg: str) -> None:
        """Cancel and await the watchdog task (if any); exceptions are debug-logged."""
        watchdog_task = self._socket_watchdog_task
        self._socket_watchdog_task = None
        if watchdog_task is None or watchdog_task.done():
            return
        watchdog_task.cancel()
        try:
            await watchdog_task
        except asyncio.CancelledError:
            pass
        except Exception:  # pragma: no cover - defensive logging
            logger.debug(failure_msg, exc_info=True)

    async def stop_inbound(self) -> None:
        """Gateway drain: close Socket Mode while the message handler is still installed (#143122).

        Bolt acks an envelope before the listener runs, so one received after the handler
        withdrawal is dropped and never redelivered. ``_running=False`` first keeps the watchdog and
        the task-done callback from reconnecting; the reconnect lock waits out a restart already past
        its ``_running`` check, so its replacement socket is the one closed here. Web API clients
        (egress) stay open.
        """
        self._running = False
        await self._cancel_socket_watchdog("[Slack] Watchdog task raised during stop_inbound")
        async with self._socket_reconnect_lock:
            await self._stop_socket_mode_handler()
