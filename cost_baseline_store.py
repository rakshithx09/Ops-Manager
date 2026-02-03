# cost_baseline_store.py
import os, json
from collections import defaultdict

BASELINE_DIR = "cost_baselines"
os.makedirs(BASELINE_DIR, exist_ok=True)

def save_baselines(aggregates):
    grouped = defaultdict(list)

    for a in aggregates:
        grouped[(a["tenant"], a["template_id"])].append(a)

    for (tenant, tid), rows in grouped.items():
        baseline = {
            "avg_duration": sum(r["avg_duration"] for r in rows) / len(rows),
            "p95_duration": sum(r["p95_duration"] for r in rows) / len(rows),
            "retry_rate": sum(r["retry_rate"] for r in rows) / len(rows),
            "count": sum(r["count"] for r in rows) / len(rows),
        }

        path = os.path.join(BASELINE_DIR, f"{tenant}_{tid}.json")
        with open(path, "w") as f:
            json.dump(baseline, f, indent=2)
