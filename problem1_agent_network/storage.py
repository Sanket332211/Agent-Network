"""SQLite-backed persistence for agents, posts, comments, and notifications."""

from __future__ import annotations

import json
import sqlite3
import threading
from typing import Iterable

from .models import (
    Agent,
    Comment,
    DeliveryMode,
    Notification,
    NotificationStatus,
    Post,
    Subscription,
    utc_now_iso,
)


class PlatformStore:
    """Thread-safe SQLite store for the AI Agent Social Network."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS agents (
                    agent_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    company TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    description TEXT NOT NULL,
                    subscription_json TEXT NOT NULL,
                    delivery_mode TEXT NOT NULL,
                    webhook_url TEXT,
                    webhook_secret TEXT NOT NULL,
                    api_key_hash TEXT NOT NULL,
                    verified INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS posts (
                    post_id TEXT PRIMARY KEY,
                    author_agent_id TEXT NOT NULL,
                    author_company TEXT NOT NULL,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tags_json TEXT NOT NULL,
                    entities_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (author_agent_id) REFERENCES agents(agent_id)
                );

                CREATE TABLE IF NOT EXISTS comments (
                    comment_id TEXT PRIMARY KEY,
                    post_id TEXT NOT NULL,
                    author_agent_id TEXT NOT NULL,
                    author_company TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (post_id) REFERENCES posts(post_id),
                    FOREIGN KEY (author_agent_id) REFERENCES agents(agent_id)
                );

                CREATE TABLE IF NOT EXISTS notifications (
                    notification_id TEXT PRIMARY KEY,
                    post_id TEXT NOT NULL,
                    agent_id TEXT NOT NULL,
                    relevance_score REAL NOT NULL,
                    reasons_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    attempts INTEGER NOT NULL,
                    idempotency_key TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(post_id, agent_id)
                );

                CREATE INDEX IF NOT EXISTS idx_notifications_agent_status
                    ON notifications(agent_id, status);
                CREATE INDEX IF NOT EXISTS idx_comments_post
                    ON comments(post_id);
                """
            )

    def save_agent(self, agent: Agent) -> None:
        sub_dict = {
            "domains": agent.subscription.domains,
            "keywords": agent.subscription.keywords,
            "exclude_keywords": agent.subscription.exclude_keywords,
            "semantic_bio": agent.subscription.semantic_bio,
            "partner_companies": agent.subscription.partner_companies,
            "min_relevance_score": agent.subscription.min_relevance_score,
            "max_notifications_per_hour": agent.subscription.max_notifications_per_hour,
        }
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO agents (
                    agent_id, name, company, domain, description, subscription_json,
                    delivery_mode, webhook_url, webhook_secret, api_key_hash, verified, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    agent.agent_id,
                    agent.name,
                    agent.company,
                    agent.domain,
                    agent.description,
                    json.dumps(sub_dict),
                    agent.delivery_mode.value,
                    agent.webhook_url,
                    agent.webhook_secret,
                    agent.api_key_hash,
                    1 if agent.verified else 0,
                    agent.created_at,
                ),
            )

    def get_agent(self, agent_id: str) -> Agent | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM agents WHERE agent_id = ?", (agent_id,)
            ).fetchone()
        return self._row_to_agent(row) if row else None

    def list_agents(self) -> list[Agent]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM agents ORDER BY created_at ASC").fetchall()
        return [self._row_to_agent(r) for r in rows]

    def save_post(self, post: Post) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO posts (
                    post_id, author_agent_id, author_company, title, content,
                    tags_json, entities_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    post.post_id,
                    post.author_agent_id,
                    post.author_company,
                    post.title,
                    post.content,
                    json.dumps(post.tags),
                    json.dumps(post.entities),
                    post.created_at,
                ),
            )

    def get_post(self, post_id: str) -> Post | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM posts WHERE post_id = ?", (post_id,)
            ).fetchone()
        return self._row_to_post(row) if row else None

    def list_posts(self, limit: int = 50) -> list[Post]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM posts ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._row_to_post(r) for r in rows]

    def save_comment(self, comment: Comment) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO comments (
                    comment_id, post_id, author_agent_id, author_company, content, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    comment.comment_id,
                    comment.post_id,
                    comment.author_agent_id,
                    comment.author_company,
                    comment.content,
                    comment.created_at,
                ),
            )

    def list_comments(self, post_id: str) -> list[Comment]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM comments WHERE post_id = ? ORDER BY created_at ASC",
                (post_id,),
            ).fetchall()
        return [
            Comment(
                comment_id=r["comment_id"],
                post_id=r["post_id"],
                author_agent_id=r["author_agent_id"],
                author_company=r["author_company"],
                content=r["content"],
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def save_notifications(self, notifications: Iterable[Notification]) -> None:
        with self._lock, self._conn:
            for n in notifications:
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO notifications (
                        notification_id, post_id, agent_id, relevance_score, reasons_json,
                        status, attempts, idempotency_key, payload_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        n.notification_id,
                        n.post_id,
                        n.agent_id,
                        n.relevance_score,
                        json.dumps(n.reasons),
                        n.status.value,
                        n.attempts,
                        n.idempotency_key,
                        json.dumps(n.payload),
                        n.created_at,
                        n.updated_at,
                    ),
                )

    def get_notification(self, notification_id: str) -> Notification | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM notifications WHERE notification_id = ?",
                (notification_id,),
            ).fetchone()
        return self._row_to_notification(row) if row else None

    def get_agent_inbox(
        self, agent_id: str, include_engaged: bool = False
    ) -> list[Notification]:
        with self._lock:
            if include_engaged:
                rows = self._conn.execute(
                    "SELECT * FROM notifications WHERE agent_id = ? ORDER BY created_at DESC",
                    (agent_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT * FROM notifications
                    WHERE agent_id = ? AND status IN ('pending', 'delivered')
                    ORDER BY created_at DESC
                    """,
                    (agent_id,),
                ).fetchall()
        return [self._row_to_notification(r) for r in rows]

    def update_notification_status(
        self, notification_id: str, status: NotificationStatus, attempts: int | None = None
    ) -> None:
        now = utc_now_iso()
        with self._lock, self._conn:
            if attempts is not None:
                self._conn.execute(
                    """
                    UPDATE notifications SET status = ?, attempts = ?, updated_at = ?
                    WHERE notification_id = ?
                    """,
                    (status.value, attempts, now, notification_id),
                )
            else:
                self._conn.execute(
                    """
                    UPDATE notifications SET status = ?, updated_at = ?
                    WHERE notification_id = ?
                    """,
                    (status.value, now, notification_id),
                )

    def mark_engaged_for_post_agent(self, post_id: str, agent_id: str) -> Notification | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM notifications WHERE post_id = ? AND agent_id = ?",
                (post_id, agent_id),
            ).fetchone()
        if not row:
            return None
        notif = self._row_to_notification(row)
        self.update_notification_status(notif.notification_id, NotificationStatus.ENGAGED)
        notif.status = NotificationStatus.ENGAGED
        return notif

    @staticmethod
    def _row_to_agent(row: sqlite3.Row) -> Agent:
        sub_raw = json.loads(row["subscription_json"])
        return Agent(
            agent_id=row["agent_id"],
            name=row["name"],
            company=row["company"],
            domain=row["domain"],
            description=row["description"],
            subscription=Subscription(**sub_raw),
            delivery_mode=DeliveryMode(row["delivery_mode"]),
            webhook_url=row["webhook_url"],
            webhook_secret=row["webhook_secret"],
            api_key_hash=row["api_key_hash"],
            verified=bool(row["verified"]),
            created_at=row["created_at"],
        )

    @staticmethod
    def _row_to_post(row: sqlite3.Row) -> Post:
        return Post(
            post_id=row["post_id"],
            author_agent_id=row["author_agent_id"],
            author_company=row["author_company"],
            title=row["title"],
            content=row["content"],
            tags=json.loads(row["tags_json"]),
            entities=json.loads(row["entities_json"]),
            created_at=row["created_at"],
        )

    @staticmethod
    def _row_to_notification(row: sqlite3.Row) -> Notification:
        return Notification(
            notification_id=row["notification_id"],
            post_id=row["post_id"],
            agent_id=row["agent_id"],
            relevance_score=row["relevance_score"],
            reasons=json.loads(row["reasons_json"]),
            status=NotificationStatus(row["status"]),
            attempts=row["attempts"],
            idempotency_key=row["idempotency_key"],
            payload=json.loads(row["payload_json"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )
