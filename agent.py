"""
AI Customer Support Agent with RAG + Memory
============================================
Handles customer tickets using your knowledge base, remembers past interactions,
escalates intelligently, and drafts human-like replies.

Real-world use: SaaS companies, e-commerce stores, any business with support volume.
"""

import os, json
from datetime import datetime
from openai import OpenAI
from typing import Optional

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# ── KNOWLEDGE BASE (In production: replace with Pinecone/Weaviate vector DB) ─

KNOWLEDGE_BASE = {
    "refund_policy": "We offer full refunds within 30 days of purchase. After 30 days, store credit only. Digital products are non-refundable once downloaded.",
    "shipping": "Standard shipping 5-7 days ($4.99). Express 2-day ($14.99). Free shipping on orders over $50. We ship to 45 countries.",
    "account_issues": "To reset password: go to login page > 'Forgot Password' > enter email. Check spam folder. Accounts locked after 5 failed attempts — contact support to unlock.",
    "product_warranty": "All hardware products carry a 1-year manufacturer warranty. Software subscriptions include 99.9% uptime SLA. Extended warranty available for $29/year.",
    "cancellation": "Cancel anytime from Account > Subscription > Cancel. You keep access until the billing period ends. No cancellation fees.",
    "pricing": "Starter: $29/mo (1 user). Pro: $79/mo (5 users). Enterprise: Custom pricing. Annual plans save 20%. Student discount: 40% off with .edu email.",
    "integrations": "We integrate with Slack, Zapier, HubSpot, Salesforce, Google Workspace, and 200+ tools via our REST API. Webhooks available on Pro+.",
    "data_privacy": "We are GDPR and CCPA compliant. Data stored in AWS us-east-1. You can request data export or deletion at any time from Account Settings.",
}

# ── CONVERSATION MEMORY ───────────────────────────────────────────────────────

class ConversationMemory:
    def __init__(self):
        self.sessions = {}  # ticket_id → history

    def get_history(self, ticket_id: str) -> list:
        return self.sessions.get(ticket_id, [])

    def add_message(self, ticket_id: str, role: str, content: str):
        if ticket_id not in self.sessions:
            self.sessions[ticket_id] = []
        self.sessions[ticket_id].append({"role": role, "content": content})

    def get_context_string(self, ticket_id: str) -> str:
        history = self.get_history(ticket_id)
        if not history:
            return "No previous interactions."
        return "\n".join([f"{m['role'].upper()}: {m['content']}" for m in history[-6:]])

memory = ConversationMemory()


# ── RAG: KNOWLEDGE RETRIEVAL ─────────────────────────────────────────────────

def retrieve_relevant_knowledge(query: str) -> str:
    """Simple keyword-based retrieval. In production: use embeddings + Pinecone."""
    query_lower = query.lower()
    relevant = []

    keyword_map = {
        "refund": "refund_policy",
        "money back": "refund_policy",
        "return": "refund_policy",
        "ship": "shipping",
        "delivery": "shipping",
        "track": "shipping",
        "password": "account_issues",
        "login": "account_issues",
        "account": "account_issues",
        "warranty": "product_warranty",
        "broken": "product_warranty",
        "cancel": "cancellation",
        "unsubscribe": "cancellation",
        "price": "pricing",
        "cost": "pricing",
        "plan": "pricing",
        "integrate": "integrations",
        "connect": "integrations",
        "api": "integrations",
        "privacy": "data_privacy",
        "gdpr": "data_privacy",
        "data": "data_privacy",
    }

    found_keys = set()
    for keyword, kb_key in keyword_map.items():
        if keyword in query_lower and kb_key not in found_keys:
            relevant.append(f"[{kb_key.upper()}]: {KNOWLEDGE_BASE[kb_key]}")
            found_keys.add(kb_key)

    return "\n\n".join(relevant) if relevant else "No specific policy found. Use general knowledge."


# ── INTENT CLASSIFIER ────────────────────────────────────────────────────────

def classify_intent(message: str) -> dict:
    """Classify ticket intent and urgency."""
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{
            "role": "user",
            "content": f"""Classify this customer support message.
Return JSON with:
- intent: one of [refund, shipping, account, billing, bug, feature_request, complaint, general]
- urgency: one of [low, medium, high, critical]
- sentiment: one of [positive, neutral, frustrated, angry]
- needs_human: boolean (true if complex, legal, or very angry)

Message: "{message}"
"""
        }],
        response_format={"type": "json_object"},
        max_tokens=150,
    )
    return json.loads(response.choices[0].message.content)


# ── RESPONSE GENERATOR ───────────────────────────────────────────────────────

def generate_response(ticket_id: str, customer_name: str, message: str, classification: dict) -> dict:
    """Generate empathetic, accurate support response."""
    knowledge = retrieve_relevant_knowledge(message)
    history   = memory.get_context_string(ticket_id)

    system_prompt = """You are Alex, a senior customer support specialist. 
Your tone is warm, empathetic, and solution-focused. Never be robotic.
Rules:
- Always acknowledge the customer's frustration before solving
- Give ONE clear solution, not a list of maybes
- If you don't know something, say so honestly
- End with a genuine offer to help further
- Keep responses under 120 words
- Use the customer's first name once"""

    user_prompt = f"""
Customer: {customer_name}
Message: {message}
Intent: {classification['intent']} | Urgency: {classification['urgency']} | Sentiment: {classification['sentiment']}

Relevant Policy/Knowledge:
{knowledge}

Previous conversation:
{history}

Write a support response:
"""

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
        max_tokens=300,
    )

    reply = response.choices[0].message.content

    # Store in memory
    memory.add_message(ticket_id, "customer", message)
    memory.add_message(ticket_id, "agent", reply)

    return {
        "ticket_id":    ticket_id,
        "reply":        reply,
        "classification": classification,
        "escalate":     classification.get("needs_human", False),
        "timestamp":    datetime.now().isoformat(),
    }


# ── ESCALATION HANDLER ───────────────────────────────────────────────────────

def handle_escalation(ticket: dict, customer_email: str):
    """Flag ticket for human review and send acknowledgement."""
    print(f"\n🚨 ESCALATING ticket {ticket['ticket_id']} to human agent")
    print(f"   Reason: {ticket['classification']['sentiment']} customer, intent={ticket['classification']['intent']}")
    # In production: create Zendesk/Freshdesk ticket, notify Slack, send email
    return {
        "action": "escalated",
        "assigned_to": "senior_support_team",
        "customer_email": customer_email,
        "ticket_id": ticket["ticket_id"],
    }


# ── MAIN SUPPORT LOOP ────────────────────────────────────────────────────────

def process_ticket(ticket_id: str, customer_name: str, customer_email: str, message: str) -> dict:
    """Full pipeline: classify → retrieve → respond → escalate if needed."""
    print(f"\n📨 New ticket [{ticket_id}] from {customer_name}")
    print(f"   Message: {message[:80]}...")

    classification = classify_intent(message)
    print(f"   Intent: {classification['intent']} | Urgency: {classification['urgency']} | Needs human: {classification['needs_human']}")

    ticket = generate_response(ticket_id, customer_name, message, classification)

    if ticket["escalate"]:
        handle_escalation(ticket, customer_email)

    print(f"\n💬 RESPONSE:\n{ticket['reply']}")
    return ticket


# ── DEMO RUN ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    test_tickets = [
        ("TKT-001", "James",  "james@email.com",  "I want a refund. I bought your software 2 weeks ago and it doesn't work at all."),
        ("TKT-002", "Maria",  "maria@email.com",  "Hi, where is my order? It's been 10 days and I have no tracking info."),
        ("TKT-003", "David",  "david@email.com",  "I'm FURIOUS. You charged me twice this month and nobody is responding to my emails!!"),
        ("TKT-004", "Lisa",   "lisa@email.com",   "How do I connect your tool to Slack?"),
        ("TKT-001", "James",  "james@email.com",  "I already told you — the software crashes every time I open it. This is unacceptable."),
    ]

    for ticket_id, name, email, msg in test_tickets:
        process_ticket(ticket_id, name, email, msg)
        print("\n" + "─" * 60)
