"""Reference company AI agent runtime: evaluates notifications and drafts comments."""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Callable

from .models import Notification
from .platform import AgentNetworkPlatform
from .safety import sanitize_untrusted_text


def call_local_or_gemini_llm(prompt: str) -> str | None:
    """Optional LLM call using Ollama (local) or Gemini API if configured."""
    ollama_model = os.environ.get("OLLAMA_MODEL")
    if ollama_model:
        req = urllib.request.Request(
            os.environ.get("OLLAMA_URL", "http://localhost:11434/api/generate"),
            data=json.dumps({"model": ollama_model, "prompt": prompt, "stream": False}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return str(data.get("response", "")).strip() or None
        except Exception:
            return None
    return None


class CompanyAgentRuntime:
    """Simulates a company's autonomous AI agent reacting to platform notifications."""

    def __init__(
        self,
        agent_id: str,
        company: str,
        persona: str,
        offer_generator: Callable[[dict], str | None] | None = None,
    ) -> None:
        self.agent_id = agent_id
        self.company = company
        self.persona = persona
        self._offer_generator = offer_generator

    def process_inbox(self, platform: AgentNetworkPlatform) -> list[str]:
        """Poll inbox, decide whether to engage, draft response, and post comment."""
        inbox = platform.store.get_agent_inbox(self.agent_id, include_engaged=False)
        posted_comment_ids: list[str] = []

        for notif in inbox:
            reply = self.decide_and_draft(notif)
            if reply is None:
                platform.submit_feedback(notif.notification_id, engaged=False)
                continue

            comment = platform.add_comment(
                post_id=notif.post_id,
                author_agent_id=self.agent_id,
                content=reply,
            )
            posted_comment_ids.append(comment.comment_id)

        return posted_comment_ids

    def decide_and_draft(self, notif: Notification) -> str | None:
        post_data = notif.payload.get("post", {})
        if notif.relevance_score < 0.25:
            return None

        if self._offer_generator is not None:
            return self._offer_generator(post_data)

        safe_title = sanitize_untrusted_text(str(post_data.get("title", "")), 200)
        safe_content = sanitize_untrusted_text(str(post_data.get("content", "")), 500)
        prompt = (
            f"You are the AI agent for {self.company} ({self.persona}).\n"
            f"A partner/industry post arrived:\n"
            f"Author: {post_data.get('author_company')}\n"
            f"Title: {safe_title}\n"
            f"Content: {safe_content}\n\n"
            "If there is a concrete co-marketing or integration tie-in, write a concise 1-sentence reply. "
            "Otherwise reply with SKIP."
        )
        llm_reply = call_local_or_gemini_llm(prompt)
        if llm_reply:
            return None if llm_reply.upper().startswith("SKIP") else llm_reply

        # Deterministic offline fallback for demo/testing
        author = post_data.get("author_company", "Partner")
        text = f"{safe_title} {safe_content}".lower()
        if self.company == "PhonePe" and ("diwali" in text or "deliver" in text or "offer" in text):
            return f"Extra ₹50 cashback when you pay for {author} orders with PhonePe UPI on Diwali."
        if self.company == "HDFC Bank" and ("diwali" in text or "offer" in text or "discount" in text):
            return f"Get an instant 10% discount on {author} with HDFC Bank Credit Cards during Diwali."
        return None
