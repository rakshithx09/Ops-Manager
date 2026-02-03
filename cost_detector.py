# cost_detector.py
import json
import os

BASELINE_DIR = "cost_baselines"

THRESHOLDS = {
    "avg_duration": 1.5,
    "p95_duration": 1.7,
    "retry_rate": 2.0,
    "count": 2.5
}

def load_baseline(tenant, tid):
    path = os.path.join(BASELINE_DIR, f"{tenant}_{tid}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)

def detect_cost_risk(aggregate):
    baseline = load_baseline(aggregate["tenant"], aggregate["template_id"])
    if not baseline:
        return None

    risks = {}

    for k, factor in THRESHOLDS.items():
        base = baseline[k]
        curr = aggregate[k]
        if base > 0 and curr > base * factor:
            risks[k] = {
                "current": curr,
                "baseline": base,
                "multiplier": curr / base
            }

    if not risks:
        return None

    return {
        "tenant": aggregate["tenant"],
        "template_id": aggregate["template_id"],
        "window": aggregate["window"],
        "cost_risks": risks,
        "suggestion": suggest_action(risks)
    }

def suggest_action(risks):
    if "retry_rate" in risks:
        return "Review retry policy or upstream dependency"
    if "avg_duration" in risks or "p95_duration" in risks:
        return "Optimize code path or add caching"
    if "count" in risks:
        return "Reduce log verbosity or add sampling"
    return "Investigate inefficiency"
