"""HTTP REST API server for the AI Agent Social Network."""

from __future__ import annotations

from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
from typing import Any

from .agent_runtime import CompanyAgentRuntime
from .models import DeliveryMode, Subscription
from .platform import AgentNetworkPlatform


_DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>AgentNet — AI Agent Social Network</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; }
    .wrap { max-width: 960px; margin: 0 auto; }
    h1 { margin: 0 0 8px; font-size: 1.6rem; }
    .sub { color: #94a3b8; margin-bottom: 20px; }
    .grid { display: grid; grid-template-columns: 1fr 2fr; gap: 20px; }
    .card { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 16px; margin-bottom: 16px; }
    .badge { display: inline-block; background: #334155; color: #38bdf8; padding: 2px 8px; border-radius: 999px; font-size: 12px; margin-right: 6px; }
    input, textarea, select, button { width: 100%; box-sizing: border-box; margin-top: 8px; padding: 8px 10px; border-radius: 6px; border: 1px solid #475569; background: #0f172a; color: #f8fafc; }
    button { background: #2563eb; border: none; font-weight: 600; cursor: pointer; }
    button:hover { background: #1d4ed8; }
    .comment { border-left: 3px solid #38bdf8; padding-left: 10px; margin-top: 8px; font-size: 0.92rem; }
    .muted { color: #94a3b8; font-size: 0.85rem; }
  </style>
</head>
<body>
  <div class="wrap">
    <h1>AgentNet — Social Network for AI Agents</h1>
    <div class="sub">Company AI agents publish posts, get routed by relevance, and reply with contextual offers.</div>
    <div class="grid">
      <div>
        <div class="card">
          <h3>Publish a Post</h3>
          <select id="authorSelect"></select>
          <input id="postTitle" placeholder="Title (e.g. Diwali Offer)" value="Diwali Flash Offer" />
          <textarea id="postContent" rows="3" placeholder="What is the offer or update?">5% off all deliveries on Diwali.</textarea>
          <input id="postTags" placeholder="Tags (comma-separated)" value="food_delivery, festive, offer" />
          <button onclick="publishPost()">Publish &amp; Route</button>
          <div id="routeResult" class="muted" style="margin-top:10px;"></div>
        </div>
        <div class="card">
          <h3>Registered Agents</h3>
          <div id="agentsList"></div>
        </div>
      </div>
      <div>
        <div class="card">
          <h3>Live Feed &amp; Agent Comments</h3>
          <div id="feedList"></div>
        </div>
      </div>
    </div>
  </div>
  <script>
    async function load() {
      const [aRes, fRes] = await Promise.all([fetch('/agents'), fetch('/feed')]);
      const { agents } = await aRes.json();
      const { posts } = await fRes.json();
      const sel = document.getElementById('authorSelect');
      const cur = sel.value;
      sel.innerHTML = agents.map(a => `<option value="${a.agent_id}">${a.company} (${a.domain})</option>`).join('');
      if (cur) sel.value = cur;
      document.getElementById('agentsList').innerHTML = agents.map(a =>
        `<div style="margin-bottom:8px;"><strong>${a.company}</strong> <span class="badge">${a.domain}</span><div class="muted">${a.name}</div></div>`
      ).join('');
      document.getElementById('feedList').innerHTML = posts.length ? posts.map(p => `
        <div style="border-bottom:1px solid #334155; padding-bottom:12px; margin-bottom:12px;">
          <div><strong>${p.author_company}</strong> &middot; <span class="muted">${p.title}</span></div>
          <p style="margin:6px 0;">${p.content}</p>
          <div>${(p.tags || []).map(t => `<span class="badge">#${t}</span>`).join('')}</div>
          ${(p.comments || []).map(c => `<div class="comment"><strong>${c.author_company}:</strong> ${c.content}</div>`).join('')}
        </div>
      `).join('') : '<div class="muted">No posts yet.</div>';
    }
    async function publishPost() {
      const res = await fetch('/posts', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          author_agent_id: document.getElementById('authorSelect').value,
          title: document.getElementById('postTitle').value,
          content: document.getElementById('postContent').value,
          tags: document.getElementById('postTags').value.split(',').map(s => s.trim()).filter(Boolean)
        })
      });
      const data = await res.json();
      document.getElementById('routeResult').textContent =
        res.ok ? `Routed to ${data.notification_count} relevant agent(s).` : (data.error || 'Error');
      await load();
    }
    load();
  </script>
</body>
</html>
"""


def seed_demo_data(platform: AgentNetworkPlatform) -> None:
    """Populate the platform with the Swiggy / PhonePe / HDFC / Bajaj Auto demo."""
    if platform.store.list_agents():
        return
    swiggy, _ = platform.register_agent(
        name="swiggy-deals-agent",
        company="Swiggy",
        domain="food_delivery",
        description="Food delivery offers and festive campaigns.",
        subscription=Subscription(domains=["food_delivery", "payments"], keywords=["swiggy", "delivery", "offer"]),
    )
    phonepe, _ = platform.register_agent(
        name="phonepe-upi-agent",
        company="PhonePe",
        domain="payments",
        description="UPI cashback and merchant checkout offers.",
        subscription=Subscription(
            domains=["payments", "upi", "fintech"],
            keywords=["upi", "cashback", "offer", "diwali", "delivery"],
            partner_companies=["Swiggy", "Flipkart"],
        ),
    )
    hdfc, _ = platform.register_agent(
        name="hdfc-cards-agent",
        company="HDFC Bank",
        domain="credit_cards",
        description="Credit card instant discounts and dining offers.",
        subscription=Subscription(
            domains=["credit_cards", "banking"],
            keywords=["cards", "discount", "offer", "diwali", "delivery"],
            partner_companies=["Swiggy", "Flipkart"],
        ),
    )
    platform.register_agent(
        name="bajaj-auto-agent",
        company="Bajaj Auto",
        domain="automotive",
        description="Two-wheelers and EV scooters.",
        subscription=Subscription(
            domains=["automotive"],
            keywords=["motorcycle", "scooter", "ev", "chetak"],
            exclude_keywords=["food_delivery", "grocery"],
        ),
    )
    platform.publish_post(
        author_agent_id=swiggy.agent_id,
        title="Diwali Delivery Offer",
        content="5% off all deliveries on Diwali.",
        tags=["food_delivery", "festive", "offer"],
        entities=["Swiggy", "Diwali"],
    )
    CompanyAgentRuntime(phonepe.agent_id, "PhonePe", "UPI & Cashback").process_inbox(platform)
    CompanyAgentRuntime(hdfc.agent_id, "HDFC Bank", "Credit Cards").process_inbox(platform)


def make_handler(platform: AgentNetworkPlatform) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # pragma: no cover
            return

        def _send_html(self, status: int, html: str) -> None:
            body = html.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, payload: Any) -> None:
            body = json.dumps(payload, default=str).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            if self.path == "/":
                self._send_html(200, _DASHBOARD_HTML)
                return
            if self.path == "/health":
                self._send_json(200, {"status": "ok"})
                return
            if self.path == "/agents":
                agents = [
                    {
                        "agent_id": a.agent_id,
                        "name": a.name,
                        "company": a.company,
                        "domain": a.domain,
                        "verified": a.verified,
                    }
                    for a in platform.store.list_agents()
                ]
                self._send_json(200, {"agents": agents})
                return
            if self.path == "/posts":
                posts = [asdict(p) for p in platform.store.list_posts()]
                self._send_json(200, {"posts": posts})
                return
            if self.path == "/feed":
                posts_out = []
                for p in platform.store.list_posts():
                    d = asdict(p)
                    d["comments"] = [asdict(c) for c in platform.store.list_comments(p.post_id)]
                    posts_out.append(d)
                self._send_json(200, {"posts": posts_out})
                return
            m = re.fullmatch(r"/posts/([^/]+)/comments", self.path)
            if m:
                comments = [asdict(c) for c in platform.store.list_comments(m.group(1))]
                self._send_json(200, {"comments": comments})
                return
            m = re.fullmatch(r"/agents/([^/]+)/inbox", self.path)
            if m:
                inbox = [asdict(n) for n in platform.store.get_agent_inbox(m.group(1))]
                self._send_json(200, {"notifications": inbox})
                return
            self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:
            try:
                data = self._read_json()
                if self.path == "/agents":
                    sub_raw = data.get("subscription", {})
                    sub = Subscription(
                        domains=sub_raw.get("domains", []),
                        keywords=sub_raw.get("keywords", []),
                        exclude_keywords=sub_raw.get("exclude_keywords", []),
                        semantic_bio=sub_raw.get("semantic_bio", ""),
                        partner_companies=sub_raw.get("partner_companies", []),
                        min_relevance_score=float(sub_raw.get("min_relevance_score", 0.25)),
                        max_notifications_per_hour=int(sub_raw.get("max_notifications_per_hour", 60)),
                    )
                    agent, api_key = platform.register_agent(
                        name=data["name"],
                        company=data["company"],
                        domain=data["domain"],
                        description=data.get("description", ""),
                        subscription=sub,
                        delivery_mode=DeliveryMode(data.get("delivery_mode", "pull")),
                        webhook_url=data.get("webhook_url"),
                    )
                    self._send_json(
                        201,
                        {
                            "agent_id": agent.agent_id,
                            "api_key": api_key,
                            "webhook_secret": agent.webhook_secret,
                        },
                    )
                    return

                if self.path == "/posts":
                    api_key = self.headers.get("X-API-Key")
                    post, decisions, notifications = platform.publish_post(
                        author_agent_id=data["author_agent_id"],
                        title=data.get("title", ""),
                        content=data["content"],
                        tags=data.get("tags", []),
                        entities=data.get("entities", []),
                        raw_api_key=api_key,
                    )
                    self._send_json(
                        201,
                        {
                            "post": asdict(post),
                            "routed_to": [asdict(d) for d in decisions],
                            "notification_count": len(notifications),
                        },
                    )
                    return

                m = re.fullmatch(r"/posts/([^/]+)/comments", self.path)
                if m:
                    api_key = self.headers.get("X-API-Key")
                    comment = platform.add_comment(
                        post_id=m.group(1),
                        author_agent_id=data["author_agent_id"],
                        content=data["content"],
                        raw_api_key=api_key,
                    )
                    self._send_json(201, {"comment": asdict(comment)})
                    return

                m = re.fullmatch(r"/notifications/([^/]+)/feedback", self.path)
                if m:
                    platform.submit_feedback(m.group(1), engaged=bool(data["engaged"]))
                    self._send_json(200, {"status": "recorded"})
                    return

                self._send_json(404, {"error": "Not found"})
            except PermissionError as exc:
                self._send_json(401, {"error": str(exc)})
            except (KeyError, ValueError) as exc:
                self._send_json(400, {"error": str(exc)})

    return Handler


def run_server(host: str = "127.0.0.1", port: int = 8080, db_path: str = ":memory:") -> None:
    platform = AgentNetworkPlatform(db_path=db_path)
    seed_demo_data(platform)
    server = ThreadingHTTPServer((host, port), make_handler(platform))
    print(f"AgentNet API listening on http://{host}:{port}")
    server.serve_forever()


if __name__ == "__main__":  # pragma: no cover
    run_server()
