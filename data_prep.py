# data_prep.py
"""
Generates a larger, diverse log dataset:
- 2 tenants: 'acme' and 'beta'
- 5 templates per tenant
- 20 distinct NORMAL logs per template (>=15 required)
- Additional anomalous logs (metric + semantic)
Outputs: logs_dataset.json with entries: {tenant, log, is_anomaly}
"""
import json
import random
import os
from datetime import datetime, timedelta

OUT_FILE = "logs_dataset.json"
random.seed(42)

TENANTS = ["acme", "beta"]
TEMPLATES = {
    # templates use placeholders we will fill
    # we'll store as canonical template strings (the Drain miner will extract templates similarly)
    "auth_success": "[INFO] User <*> authenticated in <*>ms on service <*>",
    "auth_retry": "[WARN] Retry <*> for /sync for user <*>",
    "payment_processed": "[INFO] PaymentService processed transaction <*> in <*>ms",
    "payment_failed": "[ERROR] PaymentService failed transaction <*> after <*>ms",
    "queue_batch": "[INFO] Queue processed batch <*> in <*>ms"
}

USERS = ["alice","bob","carol","dan","erin","frank","gina","hank","ian","jane"]
SERVICES = ["/auth","/login","/payments","/orders","/inventory","/sync"]
TRANSACTION_IDS = list(range(800, 2000))
BATCH_IDS = list(range(10, 999))
ITEM_IDS = list(range(100, 9999))

def make_auth_success(u, ms, svc):
    return f"[INFO] User {u} authenticated in {ms}ms on service {svc}"

def make_auth_retry(retry, u):
    return f"[WARN] Retry {retry} for /sync for user {u}"

def make_payment_processed(txn, ms):
    return f"[INFO] PaymentService processed transaction {txn} in {ms}ms"

def make_payment_failed(txn, ms):
    return f"[ERROR] PaymentService failed transaction {txn} after {ms}ms"

def make_queue_batch(batch, ms):
    return f"[INFO] Queue processed batch {batch} in {ms}ms"

def generate_variation(template_key):
    # produce a single concrete log string for the given template key
    if template_key == "auth_success":
        u = random.choice(USERS)
        ms = random.randint(30, 350)   # normal latencies
        svc = random.choice(SERVICES[:2])  # auth/login
        return make_auth_success(u, ms, svc)
    if template_key == "auth_retry":
        retry = random.randint(1, 3)
        u = random.choice(USERS)
        return make_auth_retry(retry, u)
    if template_key == "payment_processed":
        txn = random.choice(TRANSACTION_IDS)
        ms = random.randint(120, 420)
        return make_payment_processed(txn, ms)
    if template_key == "payment_failed":
        txn = random.choice(TRANSACTION_IDS)
        ms = random.randint(800, 3000)  # failures may have higher ms
        return make_payment_failed(txn, ms)
    if template_key == "queue_batch":
        batch = random.choice(BATCH_IDS)
        ms = random.randint(250, 750)
        return make_queue_batch(batch, ms)
    return "UNHANDLED TEMPLATE"

def build_dataset(tenants=TENANTS, per_template=20):
    dataset = []
    # ensure deterministic-ish ordering
    for tenant in tenants:
        for tname in TEMPLATES.keys():
            # produce `per_template` *normal* logs for the template
            produced = set()
            attempts = 0
            while len(produced) < per_template and attempts < per_template * 10:
                base_log = generate_variation(tname)
                # include tenant tag as the system expects tenant metadata in the log string
                log = f"[tenant:{tenant}] {base_log}"
                if log in produced:
                    attempts += 1
                    continue
                produced.add(log)
            for log in produced:
                dataset.append({"tenant": tenant, "log": log, "is_anomaly": False})
    # add a diverse set of anomalies (metric + semantic + new templates)
    anomalies = []
    # metric anomalies - extreme latencies, huge retries, large backlog
    for tenant in tenants:
        anomalies.extend([
            {"tenant": tenant, "log": f"[tenant:{tenant}] [ERROR]anomolous very very User alice authenticated in 99999ms on service /auth", "is_anomaly": True},
            {"tenant": tenant, "log": f"[tenant:{tenant}] [ERROR] Timeout calling /payments after 300000ms", "is_anomaly": True},
            {"tenant": tenant, "log": f"[tenant:{tenant}] [WARN] Retry 10 for /sync", "is_anomaly": True},
            {"tenant": tenant, "log": f"[tenant:{tenant}] [ERROR] Kafka consumer lag exceeded threshold: 1000000 messages", "is_anomaly": True},
            {"tenant": tenant, "log": f"[tenant:{tenant}] [ERROR] Permission denied when reading /secure/key", "is_anomaly": True},
            {"tenant": tenant, "log": f"[tenant:{tenant}] [INFO] Order reprocessed due to system rollback", "is_anomaly": True},
            {"tenant": tenant, "log": f"[tenant:{tenant}] [FATAL] Unknown template: service crashed at epoch 999999999", "is_anomaly": True},
        ])
    # Mix anomalies in
    dataset += anomalies
    random.shuffle(dataset)
    return dataset

def save_dataset(dataset, path=OUT_FILE):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2)
    print(f"Saved {len(dataset)} log entries to {path}")

if __name__ == "__main__":
    ds = build_dataset(per_template=20)  # 20 normal logs per template to be safe
    save_dataset(ds)
