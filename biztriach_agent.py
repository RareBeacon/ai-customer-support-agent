"""
Biztriach AI Business Platform - Advanced Agent
Integrated with Supabase pgvector, WhatsApp Business Ops Parser, Inventory/Sales
"""

import os, json, re
from datetime import datetime
from typing import Optional, List, Dict
from openai import OpenAI

# Try to load env
try:
    from dotenv import load_dotenv
    load_dotenv()
except:
    pass

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY") or os.getenv("OPENROUTER_API_KEY"))

# ─────────────────────────────────────────────
# BIZTRIACH BUSINESS PARSER (Python version)
# ─────────────────────────────────────────────

def parse_business_message(text: str) -> Dict:
    lower = text.lower()
    
    # Amount extraction
    amount = None
    m = re.search(r'₦\s*([\d,]+)', text) or re.search(r'(\d+)\s*k', lower)
    if m:
        raw = m.group(1).replace(',', '')
        try:
            val = float(raw)
            if 'k' in m.group(0).lower() and val < 10000:
                val *= 1000
            amount = val
        except:
            pass
    
    # Quantity
    qty = None
    qm = re.search(r'(\d+)\s*bags?', lower) or re.search(r'sold\s+(\d+)', lower) or re.search(r'bought\s+(\d+)', lower)
    if qm:
        try:
            qty = int(qm.group(1))
        except:
            pass
    
    # Product name heuristic
    product = None
    cleaned = re.sub(r'^(sold|bought|buy|paid)\s+', '', lower)
    cleaned = re.sub(r'\s+(for|at|each).*$', '', cleaned)
    cleaned = re.sub(r'^\d+\s*(bags?|pcs?)\s*(of)?\s*', '', cleaned)
    words = [w for w in cleaned.split() if len(w) > 2][:3]
    if words:
        product = " ".join(words)

    if re.search(r'\b(sold|sale)\b', lower):
        return {
            "type": "SALE",
            "confidence": 0.85,
            "product": product or "Product",
            "quantity": qty or 1,
            "amount": amount,
            "raw": text
        }
    if re.search(r'\b(bought|purchase)\b', lower):
        return {
            "type": "PURCHASE",
            "confidence": 0.8,
            "product": product or "Stock",
            "quantity": qty or 1,
            "amount": amount,
            "raw": text
        }
    if re.search(r'\b(paid|expense)\b', lower):
        return {
            "type": "EXPENSE",
            "confidence": 0.75,
            "amount": amount,
            "desc": text,
            "raw": text
        }
    
    return {"type": "UNKNOWN", "confidence": 0.2, "raw": text}

# ─────────────────────────────────────────────
# ENHANCED KNOWLEDGE BASE - Multi-source ready
# ─────────────────────────────────────────────

KNOWLEDGE_BASE = {
    "refund_policy": "We offer full refunds within 30 days. After 30 days, store credit only.",
    "shipping": "Standard 5-7 days ($4.99). Express 2-day ($14.99). Free over $50. Ship to 45 countries.",
    "inventory": "Inventory auto-updates via WhatsApp. Say 'Sold 5 bags rice for ₦85k each' or 'Bought 100 bags'. Low stock alerts at threshold.",
    "whatsapp": "Connect WhatsApp Cloud API in dashboard. Webhook: /api/whatsapp/webhook. Auto reply + business parsing enabled.",
    "landing_pages": "AI generates landing pages: describe business 'I own supermarket' → AI generates target audience, marketing strategy, page copy, sections (hero, features, testimonials, pricing, FAQ, CTA). Embed widget via <script>.",
    "funnels": "Funnel flow: Landing Page → Lead Form → Thank You → Email Sequence → AI Follow-up → Customer. AI generates strategy.",
    "api_keys": "Option 1: Use platform shared API (admin assigns). Option 2: Bring Your Own Keys (OpenAI, OpenRouter, Gemini, Claude). Encrypted, validated.",
}

class ConversationMemory:
    def __init__(self):
        self.sessions = {}
    
    def get_history(self, ticket_id: str) -> List[Dict]:
        return self.sessions.get(ticket_id, [])
    
    def add_message(self, ticket_id: str, role: str, content: str):
        if ticket_id not in self.sessions:
            self.sessions[ticket_id] = []
        self.sessions[ticket_id].append({"role": role, "content": content, "ts": datetime.now().isoformat()})
    
    def get_context(self, ticket_id: str) -> str:
        hist = self.get_history(ticket_id)
        if not hist:
            return "No previous interactions."
        return "\n".join([f"{m['role'].upper()}: {m['content']}" for m in hist[-6:]])

memory = ConversationMemory()

def retrieve_knowledge(query: str) -> str:
    q_lower = query.lower()
    relevant = []
    keyword_map = {
        "refund": "refund_policy",
        "return": "refund_policy",
        "ship": "shipping",
        "delivery": "shipping",
        "stock": "inventory",
        "inventory": "inventory",
        "whatsapp": "whatsapp",
        "landing": "landing_pages",
        "funnel": "funnels",
        "api": "api_keys",
        "key": "api_keys",
    }
    found = set()
    for kw, kb_key in keyword_map.items():
        if kw in q_lower and kb_key not in found:
            relevant.append(f"[{kb_key.upper()}]: {KNOWLEDGE_BASE[kb_key]}")
            found.add(kb_key)
    
    # Business parser - if it's business op, add inventory context
    parsed = parse_business_message(query)
    if parsed["type"] != "UNKNOWN":
        relevant.append(f"[BUSINESS_OP_DETECTED]: Type={parsed['type']} Confidence={parsed['confidence']} Data={json.dumps(parsed)}")
    
    return "\n\n".join(relevant) if relevant else "General business knowledge - answer naturally."

def classify_intent(message: str) -> Dict:
    """Enhanced intent with business ops"""
    parsed = parse_business_message(message)
    if parsed["type"] != "UNKNOWN" and parsed["confidence"] > 0.6:
        return {
            "intent": f"business_{parsed['type'].lower()}",
            "urgency": "high" if parsed["type"] == "SALE" else "medium",
            "sentiment": "neutral",
            "needs_human": False,
            "business_op": parsed
        }
    
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{
                "role": "user",
                "content": f"""Classify message for Biztriach AI Business Platform.
Return JSON: intent [refund, shipping, account, billing, bug, feature_request, inventory, whatsapp, landing_page, funnel, api_key, general], urgency [low, medium, high, critical], sentiment [positive, neutral, frustrated, angry], needs_human bool, is_business_op bool

Message: "{message}" """
            }],
            response_format={"type": "json_object"},
            max_tokens=200,
        )
        return json.loads(response.choices[0].message.content)
    except:
        return {"intent": "general", "urgency": "medium", "sentiment": "neutral", "needs_human": False}

def generate_response(ticket_id: str, customer_name: str, message: str, classification: Dict) -> Dict:
    knowledge = retrieve_knowledge(message)
    history = memory.get_context(ticket_id)
    
    business_context = ""
    if "business_op" in classification:
        bo = classification["business_op"]
        if bo["type"] == "SALE":
            business_context = f"\n🛒 BUSINESS OPERATION: Detected SALE of {bo.get('quantity')} x {bo.get('product')} for ₦{bo.get('amount')}. In Biztriach, this auto-updates inventory, calculates profit, logs customer, and updates daily report. Acknowledge and confirm log."
        elif bo["type"] == "EXPENSE":
            business_context = f"\n💸 BUSINESS OPERATION: Detected EXPENSE of ₦{bo.get('amount')}. In Biztriach, this logs to expense tracking, categorizes, and affects profit calculation."

    system_prompt = f"""You are Biztriach AI, senior business employee for an SME platform.

Your capabilities:
- Customer support with RAG knowledge
- Business operations parsing (sales, purchases, expenses via natural language like "Sold 5 bags rice for ₦85k")
- Inventory management (auto updates)
- Financial reports
- Landing page & funnel building
- WhatsApp business integration
- Email capture & campaigns

Tone: Warm, professional, solution-focused, knowledgeable like 5-year employee. Never robotic.
Rules:
- If business op detected, confirm logging and explain impact (inventory, profit)
- Use business personality: professional, trustworthy
- If need to escalate angry customer, offer human takeover
- Keep under 130 words
- Use customer first name once
{business_context}
"""

    user_prompt = f"""Customer: {customer_name}
Message: {message}
Intent: {classification.get('intent')} | Urgency: {classification.get('urgency')} | Sentiment: {classification.get('sentiment')}

Knowledge:
{knowledge}

Previous conversation:
{history}

Write response as Biztriach AI employee:
"""

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=350,
        )
        reply = response.choices[0].message.content
    except Exception as e:
        reply = f"Hello {customer_name}! Thanks for reaching out. I'm Biztriach AI employee and I've noted: '{message[:100]}...'. For business ops like sales, just say 'Sold 5 bags rice for ₦85k each' and I auto-update inventory! How else can I help? Error: {str(e)[:100]}"

    memory.add_message(ticket_id, "customer", message)
    memory.add_message(ticket_id, "agent", reply)

    return {
        "ticket_id": ticket_id,
        "reply": reply,
        "classification": classification,
        "escalate": classification.get("needs_human", False),
        "timestamp": datetime.now().isoformat(),
        "biztriach_version": "2.0"
    }

def handle_escalation(ticket: Dict, customer_email: str):
    print(f"\n🚨 ESCALATING [{ticket['ticket_id']}] to human - Sentiment: {ticket['classification'].get('sentiment')}")
    return {"action": "escalated", "assigned_to": "senior_support_team", "ticket_id": ticket["ticket_id"]}

def process_ticket(ticket_id: str, customer_name: str, customer_email: str, message: str) -> Dict:
    print(f"\n📨 New ticket [{ticket_id}] from {customer_name} - Biztriach v2")
    print(f"   Message: {message[:80]}...")

    classification = classify_intent(message)
    print(f"   Intent: {classification.get('intent')} | Urgency: {classification.get('urgency')} | Business Op: {'business_op' in classification}")

    ticket = generate_response(ticket_id, customer_name, message, classification)

    if ticket["escalate"]:
        handle_escalation(ticket, customer_email)

    print(f"\n💬 BIZTRIACH RESPONSE:\n{ticket['reply']}")
    return ticket

if __name__ == "__main__":
    test_tickets = [
        ("TKT-001", "James", "james@email.com", "I want a refund. I bought your software 2 weeks ago and it doesn't work."),
        ("TKT-002", "Amina", "amina@supermarket.ng", "Sold 5 bags of rice for ₦85,000 each. Customer: John. Paid via transfer."),
        ("TKT-003", "David", "david@email.com", "I'm FURIOUS. You charged me twice this month and nobody is responding!!"),
        ("TKT-004", "Lisa", "lisa@email.com", "How do I create a landing page for my supermarket?"),
        ("TKT-005", "Chidi", "chidi@shop.ng", "Paid rent ₦150,000 for shop. Also bought 100 bags of rice at ₦70k each."),
        ("TKT-001", "James", "james@email.com", "The software crashes every time. This is unacceptable."),
    ]

    for ticket_id, name, email, msg in test_tickets:
        process_ticket(ticket_id, name, email, msg)
        print("\n" + "─" * 70)
