# Biztriach AI Business Agent v2

> One AI employee for your entire business - upgraded from AI Customer Support Agent

## What It Does (Biztriach Platform)

This agent is now part of **Biztriach - AI Business Platform** that handles:

- **Customer Support**: RAG + memory + escalation
- **Business Operations via WhatsApp**: 
  - "Sold 5 bags of rice for 85,000 each" -> Sale + Inventory -5
  - "Bought 100 bags rice at 70k each" -> Inventory +100 + Expense
  - "Paid rent 150,000" -> Expense tracking
- **Inventory, Sales, Expenses, Reports**
- **Landing Pages & Funnels + Email Campaigns**
- **WhatsApp Cloud API Integration**

## Setup
pip install -r requirements.txt
export OPENAI_API_KEY=your_key
python biztriach_agent.py

## Integration
Used in Website chat widget /api/chat and WhatsApp webhook /api/whatsapp/webhook

Built by Philip - Biztriach Founder - Lagos NG
