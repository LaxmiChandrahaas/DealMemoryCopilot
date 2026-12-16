import json
import os
import re
from pathlib import Path
from typing import Any, Optional

import requests
from fastapi.responses import FileResponse
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from groq import Groq
from pydantic import BaseModel

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

app = FastAPI(title="Deal Memory Copilot")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
HINDSIGHT_API_KEY = os.getenv("HINDSIGHT_API_KEY", "")
HINDSIGHT_BASE_URL = os.getenv("HINDSIGHT_BASE_URL", "https://api.hindsight.vectorize.io").rstrip("/")
BANK_ID = os.getenv("HINDSIGHT_BANK_ID", "deal-memory-copilot")

MODEL = "openai/gpt-oss-120b"
FALLBACK_MODEL = "qwen/qwen3-32b"

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

groq_client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

# ---- Hindsight client init (safe across SDK versions) ----
hindsight = None
hindsight_init_error = None
try:
    import hindsight_client as hc
    ClientClass = getattr(hc, "Hindsight", None) or getattr(hc, "HindsightClient", None)
    if ClientClass:
        try:
            hindsight = ClientClass(api_key=HINDSIGHT_API_KEY, base_url=HINDSIGHT_BASE_URL)
        except TypeError:
            hindsight = ClientClass(api_key=HINDSIGHT_API_KEY)
except Exception as e:
    hindsight_init_error = str(e)

# In-memory fallback so demo never hard-crashes if SDK method differs
LOCAL_MEMORIES: list[str] = []
LAST_HINDSIGHT_ERROR: Optional[str] = None


# ---------- Groq helpers ----------

def groq_json(prompt: str) -> dict:
    if not groq_client:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY missing in .env")

    last_err = None
    for model in [MODEL, FALLBACK_MODEL]:
        try:
            resp = groq_client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": "Return ONLY valid JSON. No markdown fences, no extra text.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0,
                response_format={"type": "json_object"},
            )
            text = resp.choices[0].message.content or ""
            return json.loads(text)
        except Exception as e:
            last_err = e
    raise HTTPException(status_code=500, detail=f"Groq JSON extraction failed: {last_err}")


def groq_text(prompt: str, temperature: float = 0.2) -> str:
    if not groq_client:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY missing in .env")

    last_err = None
    for model in [MODEL, FALLBACK_MODEL]:
        try:
            resp = groq_client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
            )
            return resp.choices[0].message.content or ""
        except Exception as e:
            last_err = e
    raise HTTPException(status_code=500, detail=f"Groq text generation failed: {last_err}")


# ---------- Hindsight helpers ----------

def _call_hindsight_retain(content: str):
    global LAST_HINDSIGHT_ERROR
    if hindsight is None:
        LAST_HINDSIGHT_ERROR = hindsight_init_error or "Hindsight client not initialized"
        return False

    # Try common SDK signatures
    try:
        hindsight.retain(bank_id=BANK_ID, content=content)
        return True
    except TypeError:
        pass
    except Exception as e:
        LAST_HINDSIGHT_ERROR = str(e)

    try:
        hindsight.retain(content=content, bank_id=BANK_ID)
        return True
    except Exception as e:
        LAST_HINDSIGHT_ERROR = str(e)

    for method_name in ("add", "remember", "store", "create_memory"):
        fn = getattr(hindsight, method_name, None)
        if callable(fn):
            try:
                fn(bank_id=BANK_ID, content=content)
                return True
            except Exception as e:
                LAST_HINDSIGHT_ERROR = str(e)

    return False


def store_memory(content: str):
    ok = _call_hindsight_retain(content)
    # Keep local copy as safety fallback for demo
    LOCAL_MEMORIES.append(content)
    return ok


def _normalize_recall(raw: Any) -> list[str]:
    items = []
    candidates = []

    if raw is None:
        return items

    # SDK RecallResponse object has .results
    if hasattr(raw, "results"):
        candidates = getattr(raw, "results") or []
    elif isinstance(raw, dict):
        candidates = (
            raw.get("memories")
            or raw.get("results")
            or raw.get("items")
            or raw.get("data")
            or []
        )
    elif isinstance(raw, list):
        candidates = raw

    for r in candidates:
        if isinstance(r, str):
            items.append(r)
        elif isinstance(r, dict):
            txt = (
                r.get("content")
                or r.get("text")
                or r.get("memory")
                or json.dumps(r)
            )
            items.append(str(txt))
        else:
            # SDK RecallResult object has .text / .content
            txt = getattr(r, "text", None) or getattr(r, "content", None) or str(r)
            items.append(str(txt))
    return items

def recall_memories(deal_id: str, query: str, limit: int = 10) -> list[str]:
    global LAST_HINDSIGHT_ERROR
    full_query = f"[deal:{deal_id}] {query}"
    raw = None

    if hindsight is not None:
        recall_fn = getattr(hindsight, "recall", None)
        if callable(recall_fn):
            try:
                raw = recall_fn(
                    bank_id=BANK_ID,
                    query=full_query,
                    budget="mid",
                    max_tokens=4096,
                )
            except TypeError:
                try:
                    raw = recall_fn(bank_id=BANK_ID, query=full_query)
                except Exception as e:
                    LAST_HINDSIGHT_ERROR = str(e)
            except Exception as e:
                LAST_HINDSIGHT_ERROR = str(e)

        if raw is None:
            # Safe fallback: list_memories does NOT take `query`
            for method_name in ("list_memories", "get_memories"):
                fn = getattr(hindsight, method_name, None)
                if callable(fn):
                    try:
                        raw = fn(bank_id=BANK_ID)
                        break
                    except Exception as e:
                        LAST_HINDSIGHT_ERROR = str(e)

    items = _normalize_recall(raw)

    # Keep local fallback only if Hindsight returned nothing
    if not items and LOCAL_MEMORIES:
        items = list(LOCAL_MEMORIES)

    filtered = [x for x in items if deal_id.lower() in x.lower()]
    result = filtered or items
    return result[:limit]


def load_past_deals() -> list[dict]:
    path = DATA_DIR / "past_deals.json"
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []


# ---------- Request Models ----------

class IngestRequest(BaseModel):
    deal_id: str
    call_id: str
    date: str
    raw_notes: str


class ChatRequest(BaseModel):
    deal_id: str
    question: str
    use_memory: bool = True


class OutcomeRequest(BaseModel):
    deal_id: str
    segment: str = "mid-market logistics"
    objection_type: str
    tactic: str
    outcome: str


# ---------- Endpoints ----------

@app.get("/health")
def health():
    return {
        "status": "ok",
        "bank_id": BANK_ID,
        "hindsight_client_loaded": hindsight is not None,
        "hindsight_error": LAST_HINDSIGHT_ERROR or hindsight_init_error,
        "groq_configured": bool(GROQ_API_KEY),
    }
@app.get("/")
def serve_frontend():
    index_path = ROOT_DIR / "frontend" / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return {"message": "Frontend not found"}


@app.get("/debug-hindsight")
def debug_hindsight():
    methods = []
    if hindsight is not None:
        methods = [m for m in dir(hindsight) if not m.startswith("_")]
    return {
        "client_loaded": hindsight is not None,
        "init_error": hindsight_init_error,
        "last_error": LAST_HINDSIGHT_ERROR,
        "methods": methods,
        "local_memories_count": len(LOCAL_MEMORIES),
    }


@app.get("/deals")
def get_deals():
    path = DATA_DIR / "northstar_logistics.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="data/northstar_logistics.json not found")
    return json.loads(path.read_text(encoding="utf-8"))


@app.post("/ingest")
def ingest(req: IngestRequest):
    prompt = f"""
Extract structured information from these B2B sales call notes for deal_id={req.deal_id}, call_id={req.call_id}, date={req.date}.

Return JSON with exactly these keys:
{{
  "deal_id": "{req.deal_id}",
  "call_id": "{req.call_id}",
  "date": "{req.date}",
  "participants": [{{"name": "...", "role": "..."}}],
  "objections": [{{"type": "...", "detail": "...", "raised_by": "..."}}],
  "competitors": [{{"name": "...", "context": "..."}}],
  "commitments": [{{"promise": "...", "status": "open|missed|done", "owner": "Rep"}}],
  "next_steps": ["..."],
  "tactic_tried": null,
  "tactic_outcome": null
}}

Raw notes:
{req.raw_notes}
"""
    extracted = groq_json(prompt)

    stored = 0

    for p in extracted.get("participants", []) or []:
        store_memory(
            f"[deal:{req.deal_id}] [call:{req.call_id}] [date:{req.date}] "
            f"Participant {p.get('name')} ({p.get('role')}) attended."
        )
        stored += 1

    for o in extracted.get("objections", []) or []:
        store_memory(
            f"[deal:{req.deal_id}] [call:{req.call_id}] [date:{req.date}] "
            f"Objection type={o.get('type')}: {o.get('detail')} raised by {o.get('raised_by')}."
        )
        stored += 1

    for c in extracted.get("competitors", []) or []:
        store_memory(
            f"[deal:{req.deal_id}] [call:{req.call_id}] [date:{req.date}] "
            f"Competitor mentioned: {c.get('name')} — {c.get('context')}."
        )
        stored += 1

    for m in extracted.get("commitments", []) or []:
        store_memory(
            f"[deal:{req.deal_id}] [call:{req.call_id}] [date:{req.date}] "
            f"Commitment: {m.get('promise')} | status={m.get('status')} | owner={m.get('owner')}."
        )
        stored += 1

    for n in extracted.get("next_steps", []) or []:
        store_memory(
            f"[deal:{req.deal_id}] [call:{req.call_id}] [date:{req.date}] "
            f"Next step: {n}."
        )
        stored += 1

    return {"status": "stored", "stored_count": stored, "extracted": extracted}


@app.get("/brief/{deal_id}")
def pre_call_brief(deal_id: str, use_memory: bool = True):
    if not use_memory:
        generic = groq_text(
            "Give a generic 60-second B2B sales pre-call brief. "
            "Do not reference any specific deal history.",
            temperature=0.3,
        )
        return {
            "deal_id": deal_id,
            "use_memory": False,
            "brief": generic,
            "memories_used": [],
        }

    memories = recall_memories(
        deal_id,
        "stakeholders objections competitors commitments missed follow-ups next steps",
        limit=20,
    )
    past_deals = load_past_deals()

    prompt = f"""
You are Deal Memory Copilot preparing a sales rep for their next call on deal '{deal_id}'.

Memories recalled from Hindsight:
{json.dumps(memories, indent=2)}

Past tactic outcomes from similar deals:
{json.dumps(past_deals, indent=2)}

Write a concise 60-second pre-call brief with:
1. Deal summary (2 lines)
2. Stakeholders & concerns
3. Open objections
4. Competitors mentioned
5. Missed commitments / follow-ups
6. Recommended talk track based on tactics that worked in past deals

Be specific. Cite which memory or past tactic supports each recommendation.
"""
    brief = groq_text(prompt, temperature=0.2)
    return {
        "deal_id": deal_id,
        "use_memory": True,
        "brief": brief,
        "memories_used": memories,
        "past_tactics": past_deals,
    }


@app.post("/chat")
def chat(req: ChatRequest):
    if not req.use_memory:
        answer = groq_text(req.question, temperature=0.3)
        return {
            "answer": answer,
            "use_memory": False,
            "citations": [],
        }

    memories = recall_memories(req.deal_id, req.question, limit=15)
    prompt = f"""
Answer the sales rep's question about deal '{req.deal_id}' using the recalled deal memories below.
Be specific and mention who said what, when, and what was promised.
If something is not in the memories, say so clearly.

Recalled memories:
{json.dumps(memories, indent=2)}

Question: {req.question}
"""
    answer = groq_text(prompt, temperature=0.1)
    return {
        "answer": answer,
        "use_memory": True,
        "citations": memories,
    }


@app.post("/outcome")
def record_outcome(req: OutcomeRequest):
    memory_text = (
        f"[deal:{req.deal_id}] [segment:{req.segment}] [objection:{req.objection_type}] "
        f"Tactic '{req.tactic}' tried with outcome '{req.outcome}'."
    )
    store_memory(memory_text)
    return {"status": "recorded", "memory": memory_text}


@app.get("/timeline/{deal_id}")
def timeline(deal_id: str):
    memories = recall_memories(deal_id, "call history participants objections commitments", limit=50)
    return {"deal_id": deal_id, "count": len(memories), "memories": memories}