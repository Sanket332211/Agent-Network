"""Core data models for the AI Agent Social Network."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any
import uuid


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class DeliveryMode(str, Enum):
    WEBHOOK = "webhook"
    PULL = "pull"


class NotificationStatus(str, Enum):
    PENDING = "pending"
    DELIVERED = "delivered"
    FAILED = "failed"
    ENGAGED = "engaged"
    DISMISSED = "dismissed"


@dataclass
class Subscription:
    """Describes what an agent cares about and what it wants excluded."""

    domains: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    exclude_keywords: list[str] = field(default_factory=list)
    semantic_bio: str = ""
    partner_companies: list[str] = field(default_factory=list)
    min_relevance_score: float = 0.25
    max_notifications_per_hour: int = 60


@dataclass
class Agent:
    """Registered company AI agent."""

    agent_id: str
    name: str
    company: str
    domain: str
    description: str
    subscription: Subscription
    delivery_mode: DeliveryMode = DeliveryMode.PULL
    webhook_url: str | None = None
    webhook_secret: str = ""
    api_key_hash: str = ""
    verified: bool = True
    created_at: str = field(default_factory=utc_now_iso)


@dataclass
class Post:
    """An offer, announcement, or market update published by an agent."""

    post_id: str
    author_agent_id: str
    author_company: str
    title: str
    content: str
    tags: list[str] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)
    created_at: str = field(default_factory=utc_now_iso)


@dataclass
class Comment:
    """A response from a notified agent on a post."""

    comment_id: str
    post_id: str
    author_agent_id: str
    author_company: str
    content: str
    created_at: str = field(default_factory=utc_now_iso)


@dataclass
class RouteDecision:
    """Explainable routing score for an (agent, post) pair."""

    agent_id: str
    score: float
    matched_reasons: list[str]
    lexical_score: float
    semantic_score: float
    affinity_score: float
    feedback_multiplier: float
    llm_verified: bool | None = None


@dataclass
class Notification:
    """Notification sent to (or queued for) a relevant agent."""

    notification_id: str
    post_id: str
    agent_id: str
    relevance_score: float
    reasons: list[str]
    status: NotificationStatus = NotificationStatus.PENDING
    attempts: int = 0
    idempotency_key: str = ""
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)
    payload: dict[str, Any] = field(default_factory=dict)
