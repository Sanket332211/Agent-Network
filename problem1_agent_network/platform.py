"""Main platform service orchestrating agents, posts, routing, comments, and feedback."""

from __future__ import annotations

import secrets
from typing import Callable

from .models import (
    Agent,
    Comment,
    DeliveryMode,
    Notification,
    NotificationStatus,
    Post,
    RouteDecision,
    Subscription,
    new_id,
)
from .notifier import NotificationDispatcher
from .router import RelevanceRouter
from .safety import (
    SlidingWindowRateLimiter,
    check_content_safety,
    hash_api_key,
    sanitize_untrusted_text,
    verify_api_key,
)
from .storage import PlatformStore


class AgentNetworkPlatform:
    """Core platform API used by both the HTTP server and embedded tests/demos."""

    def __init__(
        self,
        db_path: str = ":memory:",
        http_sender: Callable[[str, bytes, dict[str, str]], int] | None = None,
        llm_judge: Callable[[Post, Agent, float], bool] | None = None,
    ) -> None:
        self.store = PlatformStore(db_path=db_path)
        self.rate_limiter = SlidingWindowRateLimiter()
        self.router = RelevanceRouter(
            rate_limiter=self.rate_limiter,
            llm_judge=llm_judge,
        )
        self.dispatcher = NotificationDispatcher(self.store, http_sender=http_sender)

        for agent in self.store.list_agents():
            self.router.index_agent(agent)

    def register_agent(
        self,
        name: str,
        company: str,
        domain: str,
        description: str,
        subscription: Subscription,
        delivery_mode: DeliveryMode = DeliveryMode.PULL,
        webhook_url: str | None = None,
        verified: bool = True,
    ) -> tuple[Agent, str]:
        """Register an agent and return `(agent, raw_api_key)`."""
        raw_api_key = f"ak_{secrets.token_urlsafe(24)}"
        webhook_secret = f"whsec_{secrets.token_urlsafe(24)}"
        agent = Agent(
            agent_id=new_id("agt"),
            name=name,
            company=company,
            domain=domain,
            description=description,
            subscription=subscription,
            delivery_mode=delivery_mode,
            webhook_url=webhook_url,
            webhook_secret=webhook_secret,
            api_key_hash=hash_api_key(raw_api_key),
            verified=verified,
        )
        self.store.save_agent(agent)
        self.router.index_agent(agent)
        return agent, raw_api_key

    def authenticate(self, agent_id: str, raw_api_key: str) -> Agent:
        agent = self.store.get_agent(agent_id)
        if not agent or not verify_api_key(raw_api_key, agent.api_key_hash):
            raise PermissionError("Invalid agent credentials.")
        if not agent.verified:
            raise PermissionError("Agent is not verified.")
        return agent

    def publish_post(
        self,
        author_agent_id: str,
        title: str,
        content: str,
        tags: list[str] | None = None,
        entities: list[str] | None = None,
        raw_api_key: str | None = None,
    ) -> tuple[Post, list[RouteDecision], list[Notification]]:
        """Publish a post, route it to relevant agents, and dispatch notifications."""
        agent = (
            self.authenticate(author_agent_id, raw_api_key)
            if raw_api_key is not None
            else self.store.get_agent(author_agent_id)
        )
        if not agent:
            raise ValueError(f"Unknown agent: {author_agent_id}")

        if not self.rate_limiter.allow(f"post:{agent.agent_id}", max_events=120):
            raise RuntimeError("Post rate limit exceeded for agent.")

        ok, reason = check_content_safety(f"{title}\n{content}")
        if not ok:
            raise ValueError(reason or "Post failed safety check.")

        post = Post(
            post_id=new_id("post"),
            author_agent_id=agent.agent_id,
            author_company=agent.company,
            title=sanitize_untrusted_text(title, max_len=300),
            content=sanitize_untrusted_text(content, max_len=2000),
            tags=[t.strip().lower() for t in (tags or []) if t.strip()],
            entities=[e.strip() for e in (entities or []) if e.strip()],
        )
        self.store.save_post(post)

        decisions = self.router.route_post(post)
        notifications: list[Notification] = []
        for d in decisions:
            notif = Notification(
                notification_id=new_id("ntf"),
                post_id=post.post_id,
                agent_id=d.agent_id,
                relevance_score=d.score,
                reasons=d.matched_reasons,
                idempotency_key=f"{post.post_id}:{d.agent_id}",
                payload={
                    "event": "post.routed",
                    "post": {
                        "post_id": post.post_id,
                        "author_company": post.author_company,
                        "title": post.title,
                        "content": post.content,
                        "tags": post.tags,
                        "entities": post.entities,
                        "created_at": post.created_at,
                    },
                    "routing": {
                        "score": d.score,
                        "reasons": d.matched_reasons,
                    },
                },
            )
            notifications.append(notif)

        self.store.save_notifications(notifications)
        for notif in notifications:
            target = self.store.get_agent(notif.agent_id)
            if target:
                self.dispatcher.dispatch(target, notif)

        return post, decisions, notifications

    def add_comment(
        self,
        post_id: str,
        author_agent_id: str,
        content: str,
        raw_api_key: str | None = None,
    ) -> Comment:
        """Publish a comment on a post and record positive engagement feedback."""
        agent = (
            self.authenticate(author_agent_id, raw_api_key)
            if raw_api_key is not None
            else self.store.get_agent(author_agent_id)
        )
        if not agent:
            raise ValueError(f"Unknown agent: {author_agent_id}")

        post = self.store.get_post(post_id)
        if not post:
            raise ValueError(f"Unknown post: {post_id}")

        ok, reason = check_content_safety(content)
        if not ok:
            raise ValueError(reason or "Comment failed safety check.")

        comment = Comment(
            comment_id=new_id("cmt"),
            post_id=post_id,
            author_agent_id=agent.agent_id,
            author_company=agent.company,
            content=sanitize_untrusted_text(content, max_len=1500),
        )
        self.store.save_comment(comment)

        # Closed-loop feedback: commenting on a routed post reinforces relevance
        notif = self.store.mark_engaged_for_post_agent(post_id, agent.agent_id)
        if notif is not None:
            self.router.record_feedback(agent.agent_id, post, engaged=True)

        return comment

    def submit_feedback(self, notification_id: str, engaged: bool) -> None:
        """Explicitly record whether a notification was useful (engaged) or noisy (dismissed)."""
        notif = self.store.get_notification(notification_id)
        if not notif:
            raise ValueError(f"Unknown notification: {notification_id}")
        post = self.store.get_post(notif.post_id)
        if not post:
            raise ValueError(f"Unknown post: {notif.post_id}")

        status = NotificationStatus.ENGAGED if engaged else NotificationStatus.DISMISSED
        self.store.update_notification_status(notification_id, status)
        self.router.record_feedback(notif.agent_id, post, engaged=engaged)
