# predictor.py
import os
import pickle
import logging
import numpy as np
from utils import load_json, extract_fields, simple_labeler_from_template, numeric_slot_values, log_level_number
from aggregator import CostAggregator
from cost_detector import detect_cost_risk
from drain_parser import mine_templates
from embedder import TextEmbedder
from sklearn.svm import OneClassSVM
from resource_optimizer import detect_underutilization


logger = logging.getLogger("anomaly.predictor")
logger.setLevel(logging.DEBUG)
ch = logging.StreamHandler()
ch.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
logger.addHandler(ch)

MODELS_DIR = "models"
THRESHOLD = -0.5  # decision_function threshold; tune per tenant/template

def build_vector(parsed_fields, log, embedder):
    numeric = numeric_slot_values(parsed_fields)
    lv = log_level_number(log)
    emb = embedder.embed(log)
    vec = np.concatenate([np.array(numeric, dtype=np.float32), np.array([lv], dtype=np.float32), emb]).astype(np.float32)
    return vec

def load_models():
    models = {}  # (tenant, tid) -> model
    for tenant in os.listdir(MODELS_DIR):
        tdir = os.path.join(MODELS_DIR, tenant)
        if not os.path.isdir(tdir):
            continue
        for fname in os.listdir(tdir):
            if not fname.endswith(".pkl"):
                continue
            tid = fname[:-4]
            path = os.path.join(tdir, fname)
            try:
                with open(path, "rb") as f:
                    payload = pickle.load(f)
                models[(tenant, tid)] = payload["model"]
                logger.info("Loaded model %s for tenant %s", tid, tenant)
            except Exception as e:
                logger.exception("Failed to load model %s: %s", path, e)
    return models

def detect(dataset_path="logs_dataset.json"):
    data = load_json(dataset_path)
    logs = [row["log"] for row in data]
    mined = mine_templates(logs)
    registry = mined["registry"]
    labels_by_template = mined["labels"]
    log_to_template = mined["log_to_tmpl"]
    cost_agg = CostAggregator()


    embedder = TextEmbedder()
    models = load_models()

    results = []
    for row in data:
        tenant = row["tenant"]
        log = row["log"]
        expected = row.get("is_anomaly", None)
        tmpl = log_to_template.get(log)
        parsed = {}
        tid = None
        if tmpl:
            tid = next((k for k,v in registry.items() if v==tmpl), None)
            labels = labels_by_template.get(tmpl, simple_labeler_from_template(tmpl))
            parsed = extract_fields(tmpl, log, labels)
            ts = row.get("ts")
            if tmpl and tid is not None and not row.get("is_anomaly", False):
              cost_agg.add(tenant, tid, tmpl, log, labels, ts)
            

        else:
            # unknown template -> mark anomaly by policy
            logger.debug("Unknown template for log: %s", log)
        vec = build_vector(parsed, log, embedder)
        model = models.get((tenant, tid))
        score = None
        is_anom = False
        reason = None
        if model is None:
            # no per-template model: fallback to simple heuristic:
            # if unknown template or log level >= ERROR -> anomaly
            if tmpl is None:
                is_anom = True
                reason = "unknown_template"
            elif "[ERROR]" in log or "[FATAL]" in log:
                is_anom = True
                reason = "error_level_no_model"
            else:
                is_anom = False
                reason = "no_model_but_ok"
        else:
            score = float(model.decision_function([vec])[0])
            is_anom = score < THRESHOLD
            reason = "svm_score"
        out = {
            "tenant": tenant,
            "log": log,
            "template": tmpl,
            "parsed": parsed,
            "score": score,
            "is_anomaly": is_anom,
            "reason": reason,
            "expected": expected
        }
        logger.info("DETECTION: %s", out)
        results.append(out)

    # cost risk detection
    aggregates = cost_agg.flush()
    cost_alerts = []

    for a in aggregates:
      alert = detect_cost_risk(a)
      if alert:
        logger.warning("COST ALERT: %s", alert)
        cost_alerts.append(alert)    
    # optionally save results
    import json
    with open("cost_alerts.json", "w") as f:
        json.dump(cost_alerts, f, indent=2)
    with open("detection_results.json", "w") as f:
        json.dump(results, f, indent=2)
    logger.info("Saved detection_results.json")
    return results

if __name__ == "__main__":
    detect()
    resource_alerts = detect_underutilization()
    logger.warning("RESOURCE OPTIMIZATION ALERTS: %s", resource_alerts)
