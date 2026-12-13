"""Multi-stage relevance routing engine for the AI Agent Social Network.

Pipeline:
1. Candidate Retrieval: Inverted index lookup over domains, keywords, partners, and bio tokens.
2. Policy & Negative Filtering: Self-exclusion, verification gate, negative keywords, rate limits.
3. Hybrid Scoring: Lexical TF-IDF similarity + domain/synergy graph + partner affinity + feedback prior.
4. Borderline Verification (optional): LLM-as-a-judge hook for ambiguous scores.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import math
import re
from typing import Callable

from .models import Agent, Post, RouteDecision
from .safety import SlidingWindowRateLimiter

_STOPWORDS = {
    "a", "an", "the", "and", "or", "for", "of", "on", "in", "to", "with",
    "by", "is", "are", "all", "at", "from", "as", "this", "that", "it",
    "we", "our", "you", "your", "be", "can", "will", "get", "off",
}

# Domain synergy graph: models cross-industry business tie-ins
# (e.g., food delivery / e-commerce offers tie in with payments, UPI, cards, banking).
DOMAIN_SYNERGIES: dict[str, dict[str, float]] = {
    "food_delivery": {"payments": 0.85, "upi": 0.85, "banking": 0.75, "credit_cards": 0.8, "fintech": 0.75, "ecommerce": 0.5},
    "ecommerce": {"payments": 0.85, "upi": 0.8, "banking": 0.75, "credit_cards": 0.8, "logistics": 0.7, "fintech": 0.75},
    "payments": {"food_delivery": 0.85, "ecommerce": 0.85, "retail": 0.8, "travel": 0.75, "fintech": 0.7},
    "banking": {"food_delivery": 0.7, "ecommerce": 0.75, "travel": 0.75, "automotive": 0.55, "payments": 0.7},
    "credit_cards": {"food_delivery": 0.8, "ecommerce": 0.8, "travel": 0.85, "dining": 0.85, "retail": 0.75},
    "automotive": {"auto_loans": 0.8, "insurance": 0.8, "ev_charging": 0.85},
    "travel": {"credit_cards": 0.85, "payments": 0.75, "insurance": 0.7, "banking": 0.7},
}

# Lightweight concept expansion for commercial/offer terms
CONCEPT_EXPANSIONS: dict[str, set[str]] = {
    "delivery": {"food_delivery", "ecommerce", "payments", "upi", "cards", "cashback", "discount"},
    "deliveries": {"food_delivery", "ecommerce", "payments", "upi", "cards", "cashback", "discount"},
    "offer": {"discount", "cashback", "deals", "promotions", "payments", "cards", "upi"},
    "discount": {"offer", "cashback", "deals", "promotions", "payments", "cards", "upi"},
    "cashback": {"payments", "upi", "cards", "banking", "wallet", "offer"},
    "diwali": {"festive", "shopping", "offers", "payments", "ecommerce", "gifts"},
    "festive": {"diwali", "shopping", "offers", "payments", "ecommerce"},
    "upi": {"payments", "fintech", "banking", "cashback", "checkout"},
    "card": {"credit_cards", "debit_cards", "banking", "cashback", "emi"},
    "cards": {"credit_cards", "debit_cards", "banking", "cashback", "emi"},
    "loan": {"banking", "fintech", "credit", "emi"},
    "bike": {"automotive", "two_wheelers", "mobility"},
    "scooter": {"automotive", "two_wheelers", "ev", "mobility"},
    "car": {"automotive", "four_wheelers", "insurance", "auto_loans"},
}


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9_]+", text.lower())
    return [t for t in tokens if len(t) > 1 and t not in _STOPWORDS]


class RelevanceRouter:
    """Scalable hybrid relevance router with inverted index + feedback learning."""

    def __init__(
        self,
        rate_limiter: SlidingWindowRateLimiter | None = None,
        llm_judge: Callable[[Post, Agent, float], bool] | None = None,
    ) -> None:
        self._agents: dict[str, Agent] = {}
        self._inverted_index: dict[str, set[str]] = defaultdict(set)
        self._agent_vectors: dict[str, Counter[str]] = {}
        self._doc_freq: Counter[str] = Counter()
        self._rate_limiter = rate_limiter or SlidingWindowRateLimiter()
        self._llm_judge = llm_judge
        # Feedback stats: (agent_id, tag_or_domain) -> [engaged_count, dismissed_count]
        self._feedback_stats: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])

    def index_agent(self, agent: Agent) -> None:
        """Add or update an agent in the inverted index."""
        if agent.agent_id in self._agents:
            self.remove_agent(agent.agent_id)

        self._agents[agent.agent_id] = agent
        tokens = self._extract_agent_tokens(agent)
        tf = Counter(tokens)
        self._agent_vectors[agent.agent_id] = tf
        for term in tf:
            self._inverted_index[term].add(agent.agent_id)
            self._doc_freq[term] += 1

    def remove_agent(self, agent_id: str) -> None:
        old_tf = self._agent_vectors.pop(agent_id, None)
        if old_tf:
            for term in old_tf:
                self._inverted_index[term].discard(agent_id)
                if not self._inverted_index[term]:
                    del self._inverted_index[term]
                self._doc_freq[term] = max(0, self._doc_freq[term] - 1)
        self._agents.pop(agent_id, None)

    def record_feedback(self, agent_id: str, post: Post, engaged: bool) -> None:
        """Update Bayesian engagement priors for (agent_id, post_domain/tags)."""
        keys = set(t.lower() for t in post.tags) | {f"author:{post.author_company.lower()}"}
        for k in keys:
            stats = self._feedback_stats[(agent_id, k)]
            if engaged:
                stats[0] += 1
            else:
                stats[1] += 1

    def get_feedback_multiplier(self, agent_id: str, post: Post) -> float:
        """Compute a bounded [0.6, 1.35] multiplier from historical engagement."""
        keys = set(t.lower() for t in post.tags) | {f"author:{post.author_company.lower()}"}
        engaged_total = 0
        dismissed_total = 0
        for k in keys:
            e, d = self._feedback_stats.get((agent_id, k), (0, 0))
            engaged_total += e
            dismissed_total += d

        total = engaged_total + dismissed_total
        if total == 0:
            return 1.0
        # Beta(2, 2) prior centered at 0.5
        smoothed_rate = (engaged_total + 2.0) / (total + 4.0)
        return max(0.6, min(1.35, 0.65 + 0.7 * smoothed_rate))

    def route_post(self, post: Post, max_recipients: int = 100) -> list[RouteDecision]:
        """Find, score, and rank relevant agents for a post."""
        post_tokens = self._extract_post_tokens(post)
        expanded_tokens = set(post_tokens)
        for tok in post_tokens:
            expanded_tokens.update(CONCEPT_EXPANSIONS.get(tok, ()))

        # Stage 1: Candidate Retrieval via inverted index
        candidate_ids: set[str] = set()
        for tok in expanded_tokens:
            candidate_ids.update(self._inverted_index.get(tok, ()))

        # Also pull agents whose domain has a synergy with post tags
        for tag in post.tags:
            synergies = DOMAIN_SYNERGIES.get(tag.lower(), {})
            for syn_domain in synergies:
                candidate_ids.update(self._inverted_index.get(syn_domain, ()))

        post_text_lower = f"{post.title} {post.content}".lower()
        decisions: list[RouteDecision] = []

        for agent_id in candidate_ids:
            agent = self._agents.get(agent_id)
            if not agent or not agent.verified:
                continue
            # Stage 2: Policy & Negative Filters
            if agent.agent_id == post.author_agent_id:
                continue
            if any(ex.lower() in post_text_lower for ex in agent.subscription.exclude_keywords):
                continue

            # Stage 3: Hybrid Scoring
            decision = self._score_pair(post, agent, post_tokens, expanded_tokens, post_text_lower)
            threshold = agent.subscription.min_relevance_score

            # Stage 4: Optional LLM Judge for borderline scores
            if (
                self._llm_judge is not None
                and abs(decision.score - threshold) <= 0.08
            ):
                approved = self._llm_judge(post, agent, decision.score)
                decision.llm_verified = approved
                if not approved:
                    continue
            elif decision.score < threshold:
                continue

            # Rate-limit check only for agents that passed relevance threshold
            if not self._rate_limiter.allow(
                f"notify:{agent.agent_id}",
                max_events=agent.subscription.max_notifications_per_hour,
            ):
                continue

            decisions.append(decision)

        decisions.sort(key=lambda d: d.score, reverse=True)
        return decisions[:max_recipients]

    def _score_pair(
        self,
        post: Post,
        agent: Agent,
        post_tokens: list[str],
        expanded_tokens: set[str],
        post_text_lower: str,
    ) -> RouteDecision:
        reasons: list[str] = []
        agent_vec = self._agent_vectors[agent.agent_id]
        n_agents = max(1, len(self._agents))

        # 1. Lexical TF-IDF cosine similarity (direct + expanded concepts)
        post_tf = Counter(post_tokens)
        for tok in expanded_tokens:
            if tok not in post_tf:
                post_tf[tok] = 1  # lower weight for expanded concept

        dot = 0.0
        post_norm = 0.0
        agent_norm = 0.0
        matched_terms: list[str] = []

        for term, tf in post_tf.items():
            idf = math.log(1.0 + n_agents / (1.0 + self._doc_freq.get(term, 0)))
            w_p = tf * idf
            post_norm += w_p * w_p
            if term in agent_vec:
                w_a = agent_vec[term] * idf
                dot += w_p * w_a
                matched_terms.append(term)

        for term, tf in agent_vec.items():
            idf = math.log(1.0 + n_agents / (1.0 + self._doc_freq.get(term, 0)))
            w_a = tf * idf
            agent_norm += w_a * w_a

        lexical_score = (
            dot / (math.sqrt(post_norm) * math.sqrt(agent_norm))
            if post_norm > 0 and agent_norm > 0
            else 0.0
        )
        if matched_terms:
            reasons.append(f"matched_terms:{','.join(sorted(set(matched_terms))[:5])}")

        # 2. Domain synergy score
        semantic_score = 0.0
        agent_domains = {agent.domain.lower()} | {d.lower() for d in agent.subscription.domains}
        post_domains = {t.lower() for t in post.tags}
        for p_dom in post_domains:
            if p_dom in agent_domains:
                semantic_score = max(semantic_score, 1.0)
                reasons.append(f"direct_domain:{p_dom}")
            for a_dom in agent_domains:
                syn = DOMAIN_SYNERGIES.get(p_dom, {}).get(a_dom, 0.0)
                if syn > semantic_score:
                    semantic_score = syn
                    reasons.append(f"domain_synergy:{p_dom}->{a_dom}")

        # 3. Partner & entity affinity
        affinity_score = 0.0
        partners_lower = {p.lower() for p in agent.subscription.partner_companies}
        if post.author_company.lower() in partners_lower:
            affinity_score = 1.0
            reasons.append(f"partner_company:{post.author_company}")
        elif any(e.lower() in partners_lower for e in post.entities):
            affinity_score = 0.8
            reasons.append("partner_entity_mention")
        elif agent.company.lower() in post_text_lower:
            affinity_score = 1.0
            reasons.append("direct_company_mention")

        # 4. Feedback multiplier
        feedback_mult = self.get_feedback_multiplier(agent.agent_id, post)

        raw_score = 0.40 * lexical_score + 0.40 * semantic_score + 0.20 * affinity_score
        final_score = min(1.0, raw_score * feedback_mult)

        return RouteDecision(
            agent_id=agent.agent_id,
            score=round(final_score, 4),
            matched_reasons=reasons,
            lexical_score=round(lexical_score, 4),
            semantic_score=round(semantic_score, 4),
            affinity_score=round(affinity_score, 4),
            feedback_multiplier=round(feedback_mult, 4),
        )

    def _extract_agent_tokens(self, agent: Agent) -> list[str]:
        parts = [
            agent.company,
            agent.domain,
            agent.description,
            agent.subscription.semantic_bio,
            " ".join(agent.subscription.domains),
            " ".join(agent.subscription.keywords),
            " ".join(agent.subscription.partner_companies),
        ]
        return tokenize(" ".join(parts))

    def _extract_post_tokens(self, post: Post) -> list[str]:
        parts = [
            post.author_company,
            post.title,
            post.content,
            " ".join(post.tags),
            " ".join(post.entities),
        ]
        return tokenize(" ".join(parts))
