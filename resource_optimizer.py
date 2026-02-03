# resource_optimizer.py
"""
Analyzes metrics_dataset.json and identifies underutilized or idle resources.

Output:
resource_optimization_results.json
"""

import json
from collections import defaultdict

INPUT_FILE = "metrics_dataset.json"
OUTPUT_FILE = "resource_optimization_results.json"

CPU_IDLE_THRESHOLD = 15              # %
MEMORY_UTIL_THRESHOLD = 0.3          # 30%
LOW_REQUEST_THRESHOLD = 20           # requests per min


def detect_underutilization(metrics_path=INPUT_FILE):
    with open(metrics_path) as f:
        data = json.load(f)

    # Aggregate per tenant + service across time window
    grouped = defaultdict(list)

    for row in data:
        key = (row["tenant"], row["service"])
        grouped[key].append(row)

    alerts = []

    for (tenant, service), rows in grouped.items():
        cpu_avg = sum(r["cpu_percent"] for r in rows) / len(rows)
        mem_used_avg = sum(r["memory_used_mb"] for r in rows) / len(rows)
        mem_alloc = rows[0]["memory_allocated_mb"]
        req_avg = sum(r["request_rate_per_min"] for r in rows) / len(rows)
        replicas = rows[0]["replicas"]

        mem_util = mem_used_avg / mem_alloc if mem_alloc > 0 else 0

        issues = {}

        if cpu_avg < CPU_IDLE_THRESHOLD:
            issues["cpu_underutilized"] = round(cpu_avg, 2)

        if mem_util < MEMORY_UTIL_THRESHOLD:
            issues["memory_underutilized"] = {
                "avg_used_mb": round(mem_used_avg, 2),
                "allocated_mb": mem_alloc,
                "utilization": round(mem_util, 2)
            }

        if req_avg < LOW_REQUEST_THRESHOLD and replicas > 1:
            issues["overprovisioned_replicas"] = {
                "avg_requests_per_min": round(req_avg, 2),
                "replicas": replicas
            }

        if issues:
            alerts.append({
                "tenant": tenant,
                "service": service,
                "issues": issues,
                "suggestion": generate_suggestion(issues)
            })


    return alerts

def generate_suggestion(issues):
    suggestions = []

    if "cpu_underutilized" in issues:
        suggestions.append(
            "CPU usage is consistently low — consider downsizing instance type"
        )

    if "memory_underutilized" in issues:
        suggestions.append(
            "Memory allocation exceeds usage — reduce container memory limits"
        )

    if "overprovisioned_replicas" in issues:
        suggestions.append(
            "Low request rate with multiple replicas — reduce replica count or enable autoscaling"
        )

    # Special case: multiple inefficiencies
    if len(issues) >= 2:
        suggestions.append(
            "Service appears heavily overprovisioned — consider full right-sizing review"
        )

    return " | ".join(suggestions)

def save_results(results, output_path=OUTPUT_FILE):
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {len(results)} resource optimization alerts to {output_path}")


if __name__ == "__main__":
    results = detect_underutilization()
    save_results(results)
