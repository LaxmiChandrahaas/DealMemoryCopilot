# Deal Memory Copilot

**A Hindsight-powered AI sales agent that never forgets a deal — and gets smarter after every call.**

Built for the Hindsight Hackathon · Powered by Hindsight · Band AI Desktop · Groq

---

## What It Does

B2B sales reps lose deals because context is scattered across calls, emails, and CRM notes. Before every meeting, they waste hours reconstructing history and still forget objections, competitors, promises, and stakeholder concerns.

**Deal Memory Copilot** remembers every interaction across a deal cycle:
- Stakeholders & concerns
- Objections raised (and when)
- Competitors mentioned
- Pricing discussions
- Commitments made & missed follow-ups
- Which objection-handling tactics worked in past deals

It then generates a **60-second pre-call brief**, answers natural-language questions with **Hindsight memory citations**, and **learns from post-call outcomes**.

---

## Before vs. After Memory

| Without Hindsight Memory | With Hindsight Memory |
| --- | --- |
| Generic template: *"Ask about pain points and handle objections."* | Deal-specific: *"Priya Raman raised ERP integration risk on Call 2 & Call 4. You promised a SOC2 summary + reference call on Call 3 and missed it. LogiSense is still in play. Past mid-market logistics deals won with SOC2 summary + reference call."* |

---

## How Hindsight Memory Is Used

- **Memory Bank:** `deal-memory-copilot`
- **Store (`retain`):** Structured memories tagged with `[deal:...]`, `[call:...]`, `[date:...]`, `[segment:...]`, `[objection:...]`.
- **Recall (`recall`):** Deal-scoped semantic recall powers pre-call briefs, chat Q&A, timeline view, and tactic recommendations.
- **Learning loop (`/outcome`):** Records `tactic` + `outcome` (`won`, `advanced`, `stalled`) so future briefs recommend proven plays.

---

## Self-Driving Agent Structure

```text
agents/sales/deal-memory-copilot/
├── bank-template.json
├── IDENTITY.md
├── OBJECTION_PLAYBOOK.md
└── DEAL_MEMORY_SCHEMA.md
Installable with the official CLI:

bash
npx @vectorize-io/self-driving-agents install ./agents/sales/deal-memory-copilot --harness opencode
Tech Stack
Memory: Hindsight Cloud (hindsight-client)

LLM: Groq (openai/gpt-oss-120b, fallback qwen/qwen3-32b) with JSON validation + retries

Backend: FastAPI + Uvicorn

Frontend: Single-page dashboard (frontend/index.html)

Required Interface: Band AI Desktop (Deep-Memory-Copilot agent)

API Endpoints
Method	Endpoint	Purpose
GET	/	Deal Memory Copilot UI
GET	/health	Hindsight + Groq connection status
POST	/ingest	Extract structured memories from call notes → Hindsight
GET	/brief/{deal_id}?use_memory=true|false	Pre-call brief with/without memory
POST	/chat	Cited Q&A over deal memories
POST	/outcome	Store tactic outcome for learning
GET	/timeline/{deal_id}	Recalled deal memory timeline
Run Locally
bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
cp .env.example .env          # Add your keys
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
Seed the demo deal (in a second terminal):

bash
python backend/seed.py
Open http://127.0.0.1:8000.

Environment Variables
env
HINDSIGHT_API_KEY=...
HINDSIGHT_BANK_ID=deal-memory-copilot
HINDSIGHT_BASE_URL=https://api.hindsight.vectorize.io
GROQ_API_KEY=...
Demo Dataset
Primary Deal: Northstar Logistics ($85k ARR, mid-market logistics)

Priya Raman — VP Operations (integration risk, pricing objection)

Marcus Chen — IT Security (security questionnaire / SOC2)

Competitor: LogiSense

Missed commitment: SOC2 summary + reference call

Past Outcomes: Meridian Retail (won), Atlas Freight (advanced), Harbor Supply (stalled)

License
MIT

text

Save this as `README.md` in the project root, then commit and push:

```powershell
git add README.md
git commit -m "Add final project README"
git push




## Live Demo

https://dealmemorycopilot.onrender.com