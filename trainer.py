# trainer.py
import os
import pickle
import logging
import numpy as np
from sklearn.svm import OneClassSVM
from tqdm import tqdm

from utils import load_json, extract_fields, simple_labeler_from_template, numeric_slot_values, log_level_number, save_json
from drain_parser import mine_templates
from embedder import TextEmbedder

logger = logging.getLogger("anomaly.trainer")
logger.setLevel(logging.DEBUG)
ch = logging.StreamHandler()
ch.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
logger.addHandler(ch)

MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

def build_vector(parsed_fields, log, embedder):
    # vector as you requested: [duration_ms, retries] + [log_level_num] + [embedding]
    numeric = numeric_slot_values(parsed_fields)  # [duration_ms, retries]
    lv = log_level_number(log)
    emb = embedder.embed(log)
    vec = np.concatenate([np.array(numeric, dtype=np.float32), np.array([lv], dtype=np.float32), emb]).astype(np.float32)
    return vec

def train_models(dataset_path="logs_dataset.json"):
    data = load_json(dataset_path)
    logs = [row["log"] for row in data]
    mined = mine_templates(logs)
    registry = mined["registry"]  # TID -> template string
    labels_by_template = mined["labels"]  # template string -> labels
    log_to_template = mined["log_to_tmpl"]

    embedder = TextEmbedder()
    # organize training samples per tenant & per template (only good logs)
    samples = {}  # samples[(tenant, template_id)] = [vecs]

    for row in tqdm(data):
        tenant = row["tenant"]
        log = row["log"]
        is_anomaly = row.get("is_anomaly", False)
        tmpl = log_to_template.get(log)
        if tmpl is None:
            # unknown template -> skip training (rare)
            continue
        # map template string to template id
        tid = next((k for k,v in registry.items() if v==tmpl), None)
        if tid is None:
            continue
        if is_anomaly:
            # do not use anomalies for training
            continue
        # build labels heuristically
        labels = labels_by_template.get(tmpl, simple_labeler_from_template(tmpl))
        parsed = extract_fields(tmpl, log, labels)
        vec = build_vector(parsed, log, embedder)
        key = (tenant, tid)
        samples.setdefault(key, []).append(vec)

    # Train an SVM per (tenant, template) if we have enough samples
    for key, vecs in samples.items():
        tenant, tid = key
        if len(vecs) < 8:
            logger.warning("Skipping model for %s|%s — too few samples (%d)", tenant, tid, len(vecs))
            continue
        X = np.vstack(vecs)
        logger.info("Training OneClassSVM for tenant=%s template=%s with %d samples", tenant, tid, len(vecs))
        model = OneClassSVM(gamma="scale", nu=0.01)
        model.fit(X)
        # persist
        model_dir = os.path.join(MODELS_DIR, tenant)
        os.makedirs(model_dir, exist_ok=True)
        path = os.path.join(model_dir, f"{tid}.pkl")
        with open(path, "wb") as f:
            pickle.dump({"model": model, "dim": X.shape[1]}, f)
        logger.info("Saved model to %s", path)

if __name__ == "__main__":
    train_models()
