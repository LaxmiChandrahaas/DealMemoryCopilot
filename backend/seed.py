import json
import requests
from pathlib import Path

BASE = "http://127.0.0.1:8000"
data = json.loads(Path("data/northstar_logistics.json").read_text(encoding="utf-8"))

for call in data["calls"]:
    res = requests.post(
        f"{BASE}/ingest",
        json={
            "deal_id": data["deal_id"],
            "call_id": call["call_id"],
            "date": call["date"],
            "raw_notes": call["raw_notes"],
        },
    )
    print(call["call_id"], res.status_code)

past = json.loads(Path("data/past_deals.json").read_text(encoding="utf-8"))
for p in past:
    res = requests.post(
        f"{BASE}/outcome",
        json={
            "deal_id": p["deal_id"],
            "segment": p["segment"],
            "objection_type": p["objection_type"],
            "tactic": p["tactic"],
            "outcome": p["outcome"],
        },
    )
    print(p["deal_id"], res.status_code)