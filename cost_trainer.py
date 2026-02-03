# cost_trainer.py
import os
from utils import load_json, simple_labeler_from_template
from drain_parser import mine_templates
from aggregator import CostAggregator
from cost_baseline_store import save_baselines

def train_cost_models(dataset_path="logs_dataset.json"):
    data = load_json(dataset_path)
    logs = [r["log"] for r in data]

    mined = mine_templates(logs)
    registry = mined["registry"]
    labels_by_template = mined["labels"]
    log_to_template = mined["log_to_tmpl"]

    agg = CostAggregator()

    for row in data:
        tenant = row["tenant"]
        log = row["log"]
        ts = row.get("ts")

        tmpl = log_to_template.get(log)
        if not tmpl:
            continue

        tid = next(k for k,v in registry.items() if v == tmpl)
        labels = labels_by_template.get(tmpl, simple_labeler_from_template(tmpl))

        agg.add(tenant, tid, tmpl, log, labels, ts)

    aggregates = agg.flush()
    save_baselines(aggregates)

if __name__ == "__main__":
    train_cost_models()
