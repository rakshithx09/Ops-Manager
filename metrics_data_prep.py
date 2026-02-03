# metrics_data_prep.py
"""
Generates synthetic but realistic time-series infrastructure metrics
for multiple tenants and services.

Output:
metrics_dataset.json

Each entry represents one minute of metrics for a service.
"""

import json
import random
import time
from datetime import datetime, timedelta

OUT_FILE = "metrics_dataset.json"

TENANTS = ["acme", "beta"]

SERVICES = [
    "auth",
    "payment",
    "orders",
    "inventory",
    "search"
]

MINUTES = 180  # 3 hours of metrics
random.seed(42)


def generate_service_profile(service):
    """
    Define baseline behavior patterns per service.
    Some are intentionally underutilized.
    """
    if service == "auth":
        return {"cpu_base": 35, "traffic_base": 120}
    if service == "payment":
        return {"cpu_base": 50, "traffic_base": 80}
    if service == "orders":
        return {"cpu_base": 25, "traffic_base": 60}
    if service == "inventory":
        return {"cpu_base": 15, "traffic_base": 30}  # lightly used
    if service == "search":
        return {"cpu_base": 10, "traffic_base": 15}  # mostly idle
    return {"cpu_base": 20, "traffic_base": 40}


def generate_metrics():
    dataset = []
    start_time = datetime.utcnow()

    for tenant in TENANTS:
        for service in SERVICES:

            profile = generate_service_profile(service)

            # Simulate allocated infra
            memory_allocated_mb = random.choice([512, 1024, 2048, 4096])
            replicas = random.choice([1, 2, 3, 4])

            for i in range(MINUTES):
                ts = start_time + timedelta(minutes=i)

                # Simulate traffic variation
                traffic = max(
                    0,
                    int(random.gauss(profile["traffic_base"], 10))
                )

                # CPU usage proportional to traffic and replicas
                cpu = max(
                    0,
                    min(
                        100,
                        random.gauss(profile["cpu_base"] * (traffic / (profile["traffic_base"] + 1)), 5)
                    )
                )

                # Simulate memory usage correlated with traffic
                memory_used_mb = max(
                    50,
                    min(
                        memory_allocated_mb,
                        int(memory_allocated_mb * (cpu / 100) * random.uniform(0.5, 0.9))
                    )
                )

                network_in_mb = round(traffic * random.uniform(0.01, 0.05), 2)
                network_out_mb = round(traffic * random.uniform(0.01, 0.05), 2)

                dataset.append({
                    "tenant": tenant,
                    "service": service,
                    "timestamp": ts.isoformat(),
                    "cpu_percent": round(cpu, 2),
                    "memory_used_mb": memory_used_mb,
                    "memory_allocated_mb": memory_allocated_mb,
                    "replicas": replicas,
                    "request_rate_per_min": traffic,
                    "network_in_mb": network_in_mb,
                    "network_out_mb": network_out_mb
                })

    return dataset


def save_dataset(data):
    with open(OUT_FILE, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Saved {len(data)} metric rows to {OUT_FILE}")


if __name__ == "__main__":
    data = generate_metrics()
    save_dataset(data)
