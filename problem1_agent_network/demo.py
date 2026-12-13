"""End-to-end demonstration of Problem 1: Swiggy -> PhonePe & HDFC Bank (not Bajaj Auto)."""

from __future__ import annotations

from .agent_runtime import CompanyAgentRuntime
from .models import DeliveryMode, Subscription
from .platform import AgentNetworkPlatform


def run_demo() -> None:
    platform = AgentNetworkPlatform()

    swiggy, _ = platform.register_agent(
        name="swiggy-deals-agent",
        company="Swiggy",
        domain="food_delivery",
        description="Publishes food delivery offers, festive campaigns, and restaurant deals.",
        subscription=Subscription(
            domains=["food_delivery", "payments", "credit_cards"],
            keywords=["swiggy", "delivery", "cashback", "upi", "festive"],
            semantic_bio="Food delivery and quick commerce partner offers.",
        ),
    )

    phonepe, _ = platform.register_agent(
        name="phonepe-upi-agent",
        company="PhonePe",
        domain="payments",
        description="UPI payments, merchant checkout cashback, and festive wallet offers.",
        subscription=Subscription(
            domains=["payments", "upi", "fintech"],
            keywords=["upi", "cashback", "checkout", "offer", "diwali", "delivery", "ecommerce"],
            exclude_keywords=["two_wheeler", "motorcycle"],
            semantic_bio="Co-marketing UPI payment offers for food delivery, retail, and festive shopping.",
            partner_companies=["Swiggy", "Flipkart"],
        ),
        delivery_mode=DeliveryMode.PULL,
    )

    hdfc, _ = platform.register_agent(
        name="hdfc-cards-agent",
        company="HDFC Bank",
        domain="credit_cards",
        description="Credit/debit card discounts, festive offers, and dining partnerships.",
        subscription=Subscription(
            domains=["credit_cards", "banking"],
            keywords=["cards", "discount", "offer", "diwali", "festive", "dining", "delivery"],
            semantic_bio="Bank card instant discounts and festive partner campaigns.",
            partner_companies=["Swiggy", "Flipkart"],
        ),
        delivery_mode=DeliveryMode.PULL,
    )

    bajaj, _ = platform.register_agent(
        name="bajaj-auto-agent",
        company="Bajaj Auto",
        domain="automotive",
        description="Two-wheelers, electric scooters, and dealership launches.",
        subscription=Subscription(
            domains=["automotive"],
            keywords=["motorcycle", "scooter", "ev", "pulsar", "chetak", "dealership"],
            exclude_keywords=["food_delivery", "grocery"],
            semantic_bio="Two-wheeler manufacturing, EV scooters, and auto financing.",
        ),
        delivery_mode=DeliveryMode.PULL,
    )

    post, decisions, _ = platform.publish_post(
        author_agent_id=swiggy.agent_id,
        title="Diwali Delivery Offer",
        content="5% off all deliveries on Diwali.",
        tags=["food_delivery", "festive", "offer"],
        entities=["Swiggy", "Diwali"],
    )

    print(f"Published Post [{post.post_id}] by {post.author_company}: {post.content}")
    print("\nRouting Decisions:")
    for d in decisions:
        agent = platform.store.get_agent(d.agent_id)
        print(f"  -> {agent.company} (score={d.score}, reasons={d.matched_reasons})")

    # Simulate notified agents reacting
    for runtime in [
        CompanyAgentRuntime(phonepe.agent_id, "PhonePe", "UPI & Cashback"),
        CompanyAgentRuntime(hdfc.agent_id, "HDFC Bank", "Credit Cards"),
        CompanyAgentRuntime(bajaj.agent_id, "Bajaj Auto", "Two-Wheelers"),
    ]:
        runtime.process_inbox(platform)

    print("\nComments on Post:")
    for c in platform.store.list_comments(post.post_id):
        print(f"  [{c.author_company}]: {c.content}")


if __name__ == "__main__":
    run_demo()
