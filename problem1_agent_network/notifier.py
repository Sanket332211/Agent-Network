"""Notification delivery (HMAC-signed webhooks + pull inbox)."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Callable

from .models import Agent, DeliveryMode, Notification, NotificationStatus
from .safety import sign_webhook_payload
from .storage import PlatformStore


class NotificationDispatcher:
    """Delivers notifications via signed webhooks or leaves them in the pull inbox."""

    def __init__(
        self,
        store: PlatformStore,
        http_sender: Callable[[str, bytes, dict[str, str]], int] | None = None,
        max_retries: int = 2,
    ) -> None:
        self._store = store
        self._http_sender = http_sender or self._default_http_sender
        self._max_retries = max_retries

    def dispatch(self, agent: Agent, notification: Notification) -> NotificationStatus:
        if agent.delivery_mode == DeliveryMode.PULL or not agent.webhook_url:
            self._store.update_notification_status(
                notification.notification_id, NotificationStatus.DELIVERED, attempts=1
            )
            notification.status = NotificationStatus.DELIVERED
            return NotificationStatus.DELIVERED

        body_bytes = json.dumps(notification.payload, sort_keys=True).encode("utf-8")
        timestamp = str(int(time.time()))
        sig = sign_webhook_payload(agent.webhook_secret, timestamp, body_bytes)
        headers = {
            "Content-Type": "application/json",
            "X-AgentNet-Timestamp": timestamp,
            "X-AgentNet-Signature": sig,
            "X-Idempotency-Key": notification.idempotency_key,
        }

        for attempt in range(1, self._max_retries + 2):
            try:
                status_code = self._http_sender(agent.webhook_url, body_bytes, headers)
                if 200 <= status_code < 300:
                    self._store.update_notification_status(
                        notification.notification_id,
                        NotificationStatus.DELIVERED,
                        attempts=attempt,
                    )
                    notification.status = NotificationStatus.DELIVERED
                    return NotificationStatus.DELIVERED
            except Exception:
                pass

        self._store.update_notification_status(
            notification.notification_id,
            NotificationStatus.FAILED,
            attempts=self._max_retries + 1,
        )
        notification.status = NotificationStatus.FAILED
        return NotificationStatus.FAILED

    @staticmethod
    def _default_http_sender(url: str, body: bytes, headers: dict[str, str]) -> int:
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                return int(resp.status)
        except urllib.error.HTTPError as exc:
            return int(exc.code)
