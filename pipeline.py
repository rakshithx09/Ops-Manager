import re
import json
import logging
import numpy as np
import torch

from typing import Dict, List
from transformers import AutoTokenizer, AutoModel
from sklearn.svm import OneClassSVM
from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig
from drain3.file_persistence import FilePersistence
from google import genai

# ---------------- CONFIG ----------------

GEMINI_API_KEY = "AIzaSyD5E2k-R3uBZlo9b_VsrcFmEyEazfBP_uc"  # ⚠️ your hardcoded key for local only
GEMINI_MODEL = "gemini-2.5-flash"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DRAIN_STATE_FILE = "drain3_state.bin"

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger("gemini-pipeline")

# ---------------- GEMINI CALL ----------------

def call_gemini(prompt: str) -> Dict[str, List[str]]:
    client = genai.Client(api_key=GEMINI_API_KEY)

    strict_prompt = (
        "You are a log template labeling expert.\n"
        "Given log templates with placeholders like <*>, assign meaningful variable names.\n"
        "Return ONLY valid JSON in this exact format:\n"
        "{template: [label1, label2, ...]}\n"
        "If unsure, use var1, var2, etc. No explanations, no markdown.\n\n"
        f"Templates:\n{prompt}\n\n"
        "Example:\n"
        "{\n"
        " \"[INFO] User <*> logged in from <*> in <*>ms\": [\"user\", \"source_ip\", \"duration_ms\"]\n"
        "}\n\n"
        "Now produce JSON only:"
    )

    logger.debug("=== Gemini PROMPT START ===\n%s\n=== END PROMPT ===", strict_prompt)

    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=strict_prompt
        )

        logger.debug("=== GEMINI RAW OUTPUT START ===\n%s\n=== END ===", response.text)

        try:
            parsed = json.loads(response.text)
            return parsed
        except Exception:
            logger.warning("Gemini output was not valid JSON. Using fallback parser.")
            matches = re.findall(r'"(.+?)":\s*\[(.+?)\]', response.text)
            label_map = {
                t: [a.strip().strip('"') for a in arr.split(",")]
                for t, arr in matches
            }
            return label_map

    except Exception:
        logger.exception("❌ Gemini call failed")
        return {}


# ---------------- EMBEDDING ----------------

class TextEmbedder:
    def __init__(self):
        logger.info(f"Loading embedder: {EMBED_MODEL}")
        self.tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL)
        self.model = AutoModel.from_pretrained(EMBED_MODEL)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)

    def embed(self, text: str) -> np.ndarray:
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True
        ).to(self.device)

        with torch.no_grad():
            out = self.model(**inputs)
            emb = out.last_hidden_state.mean(dim=1).squeeze().cpu().numpy()

        return emb.astype(np.float32)


embedder = TextEmbedder()

# ---------------- ANOMALY DETECTOR ----------------

class AnomalyModel:
    def __init__(self):
        self.model = OneClassSVM(gamma="scale", nu=0.01)
        self.trained = False
        self.buffer = []

    def add(self, vector):
        self.buffer.append(vector)
        if len(self.buffer) >= 8 and not self.trained:
            X = np.vstack(self.buffer)
            self.model.fit(X)
            self.trained = True
            logger.info(f"✅ Trained anomaly model on {len(X)} samples")

    def predict(self, vector):
        if not self.trained:
            return 0.0
        return float(self.model.decision_function([vector])[0])


anomaly_model = AnomalyModel()

# ---------------- FEATURE VECTOR ----------------

def build_feature_vector(
    log: str,
    template_id: str,
    parsed: Dict[str, float],
    template_registry: Dict[str, str],
) -> np.ndarray:
    """
    Build a fixed-size feature vector:
      - one-hot of template id (stable order)
      - fixed-length numeric slot (MAX_NUMERIC) padded/truncated
      - embedding of the full log
    """
    MAX_NUMERIC = 3  # <--- tune this as needed (pad/truncate to this many numeric values)

    keys = list(template_registry.keys())
    one_hot = np.zeros(len(keys), dtype=np.float32)
    try:
        idx = keys.index(template_id)
    except ValueError:
        idx = 0
    one_hot[idx] = 1.0

    numeric_vals: List[float] = []
    for v in parsed.values():
        # ignore internal metadata keys
        if isinstance(v, str) and v.startswith("__"):
            continue
        nums = re.findall(r"\d+(?:\.\d+)?", str(v))
        if nums:
            numeric_vals.append(float(nums[0]))

    # Pad/truncate to fixed length
    if len(numeric_vals) >= MAX_NUMERIC:
        numeric_fixed = numeric_vals[:MAX_NUMERIC]
    else:
        numeric_fixed = numeric_vals + [0.0] * (MAX_NUMERIC - len(numeric_vals))

    numeric = np.array(numeric_fixed, dtype=np.float32)

    emb = embedder.embed(log)

    vec = np.concatenate([one_hot, numeric, emb]).astype(np.float32)
    return vec



# ---------------- PARSING ----------------

def extract_fields(template: str, log: str, labels: List[str]) -> Dict[str, str]:
    logger.debug(
        "Attempting extract_fields()\n template: %r\n log: %r\n labels: %s",
        template, log, labels
    )

    escaped_template = re.escape(template)
    escaped_placeholder = re.escape("<*>")
    pattern_str = escaped_template.replace(escaped_placeholder, r"(.+?)")
    anchored_pattern = "^" + pattern_str + "$"

    logger.debug("Anchored regex pattern: %s", anchored_pattern)

    prog = re.compile(anchored_pattern)
    m = prog.match(log)

    if m:
        vals = m.groups()
        parsed = {}
        for i, v in enumerate(vals):
            key = labels[i] if i < len(labels) else f"var{i+1}"
            parsed[key] = v
        parsed["__match_mode"] = "anchored"
        return parsed

    prog2 = re.compile(pattern_str)
    m2 = prog2.search(log)

    if m2:
        vals = m2.groups()
        parsed = {}
        for i, v in enumerate(vals):
            key = labels[i] if i < len(labels) else f"var{i+1}"
            parsed[key] = v
        parsed["__match_mode"] = "search"
        return parsed

    numeric_group = r"(\d+(?:\.\d+)?\s*[a-zA-Z%/]*)"
    parts = escaped_template.split(escaped_placeholder)

    reconstructed = ""
    for i, part in enumerate(parts):
        reconstructed += part
        if i < len(parts) - 1:
            reconstructed += numeric_group

    prog3 = re.compile("^" + reconstructed + "$")
    m3 = prog3.match(log)

    if m3:
        vals = m3.groups()
        parsed = {}
        for i, v in enumerate(vals):
            key = labels[i] if i < len(labels) else f"var{i+1}"
            parsed[key] = v
        parsed["__match_mode"] = "relaxed_numeric"
        return parsed

    t_tokens = template.split()
    log_tokens = log.split()
    placeholder_indices = [i for i, tk in enumerate(t_tokens) if "<*>" in tk]

    if not placeholder_indices:
        return {}

    parsed = {}

    for i, ph_idx in enumerate(placeholder_indices):
        left = t_tokens[ph_idx - 1] if ph_idx - 1 >= 0 else None
        right = t_tokens[ph_idx + 1] if ph_idx + 1 < len(t_tokens) else None

        try:
            if left:
                left_pos = log.index(left)
                start = left_pos + len(left)
            else:
                start = 0
        except ValueError:
            start = 0

        try:
            if right:
                right_pos = log.index(right, start)
                end = right_pos
            else:
                end = len(log)
        except ValueError:
            end = len(log)

        val = log[start:end].strip(" -:;[]")
        key = labels[i] if i < len(labels) else f"var{i+1}"
        parsed[key] = val

    parsed["__match_mode"] = "token_fallback"
    return parsed


# ---------------- MAIN ----------------

def main():
    logs = [
        "[INFO] User alice authenticated in 239ms on service /auth",
        "[INFO] User bob authenticated in 240ms on service /auth",
        "[INFO] User carol authenticated in 245ms on service /login",
        "[ERROR] DB connection failed after 1200ms",
        "[WARN] Slow query detected on table users took 880ms",
        "[INFO] Background job finished in 45ms",
        "[INFO] API request /orders completed in 520ms",
        "[ERROR] Timeout calling /payments after 3000ms",
        "[WARN] Memory usage at 85%",
        "[INFO] Cache hit for user123 in 2ms",
        "[INFO] Disk read took 12ms",
        "[INFO] User dan authenticated in 250ms on service /auth",
        "[INFO] User erin authenticated in 260ms on service /login",
        "[WARN] Retry 2 for /sync",
        "[INFO] API request /products completed in 430ms",
        "[INFO] API request /inventory completed in 390ms",
        "[INFO] Background job cleanup took 55ms",
        "[ERROR] DB deadlock detected on update users",
        "[WARN] CPU usage reached 92%",
        "[INFO] Service healthcheck passed in 4ms",
        "[INFO] PaymentService processed transaction 821 in 180ms",
        "[INFO] PaymentService processed transaction 822 in 175ms",
        "[WARN] PaymentService retrying transaction 823",
        "[ERROR] PaymentService failed transaction 824 after 2100ms",
        "[INFO] InventoryService reserved item 991 in 32ms",
        "[INFO] InventoryService reserved item 992 in 34ms",
        "[WARN] InventoryService low stock for item 4502",
        "[INFO] Cache rebuilt successfully in 120ms",
        "[INFO] Kafka consumer committed offset 19382",
        "[INFO] Kafka consumer committed offset 19383",
        "[ERROR] Kafka consumer lag exceeded threshold: 10240 messages",
        "[INFO] Queue processed batch 44 in 310ms",
        "[INFO] Queue processed batch 45 in 305ms",
        "[WARN] Queue backlog at 1500 messages",
        "[ERROR] Failed to push event to webhook /billing",
        "[INFO] EmailService sent email to alice in 320ms",
        "[INFO] EmailService sent email to bob in 300ms",
        "[WARN] EmailService temporary slowdown detected",
        "[ERROR] EmailService connection timeout to smtp.gmail.com",
        "[INFO] MLService predicted score=0.87 for user=2441",
        "[INFO] MLService predicted score=0.63 for user=2445",
        "[INFO] MLService model refreshed in 2200ms",
        "[WARN] MLService stale model cache detected",
        "[ERROR] Redis connection lost after 80 retries",
        "[INFO] Redis reconnected successfully in 30ms",
        "[INFO] DB connection pool size=32 active=4",
        "[INFO] Background job user_cleanup took 65ms",
        "[INFO] Cron job sync_payments completed in 1280ms",
        "[WARN] Cron job sync_payments delayed by 4m",
        "[INFO] File upload complete: invoice_441.pdf (220ms)",
        "[INFO] File upload complete: invoice_442.pdf (210ms)",
        "[INFO] Server started on port 8080 in 3200ms",
        "[INFO] Server accepted connection from 10.12.44.19",
        "[WARN] High latency observed for endpoint /analytics",
        "[INFO] analytics job processed 559 records in 980ms",
        "[INFO] analytics job processed 580 records in 1020ms",
        "[ERROR] analytics job failed on batch 562",
        "[INFO] gRPC call to InventoryService returned OK (84ms)",
        "[WARN] gRPC call to PricingService slow (244ms)",
        "[INFO] user_session expired for user=5511 after 30m idle",
        "[INFO] AuthService issued token for user=991 in 33ms",
        "[WARN] AuthService token refresh slow (380ms)",
        "[INFO] PaymentService refunded transaction 551 in 160ms",
        "[INFO] PaymentService refunded transaction 552 in 165ms",
        "[WARN] PaymentService high refund rate detected 18%",
        "[INFO] DB write took 44ms",
        "[WARN] DB write took 520ms",
        "[INFO] heartbeat check OK",
        "[INFO] heartbeat check OK",
        "[WARN] heartbeat delayed by 210ms",
        "[INFO] storage usage=71%",
        "[WARN] storage usage=92%",
        "[INFO] temp file cleaned in 4ms",
        "[WARN] temp directory had 442 orphan files",
        "[ERROR] temp file cleanup failed after 1400ms",
        "[ERROR]anomolous very very User alice authenticated in 99999ms on service /auth",
        
    ]

    cfg = TemplateMinerConfig()
    miner = TemplateMiner(
        persistence_handler=FilePersistence(DRAIN_STATE_FILE),
        config=cfg
    )

    templates = set()
    log_to_template = {}

    for log in logs:
        res = miner.add_log_message(log)
        tmpl = res.get("template_mined")
        if tmpl:
            templates.add(tmpl)
        log_to_template[log] = tmpl

    templates = list(templates)
    logger.info(f"Mined {len(templates)} templates")

    prompt = "\n".join(templates)
    label_map = call_gemini(prompt)

    logger.info(f"Got labels for {len(label_map)} templates")

    template_registry = {f"T{i}": t for i, t in enumerate(templates)}

    for log in logs[0:76]:
        tmpl = log_to_template[log]
        labels = label_map.get(tmpl, [])
        parsed = extract_fields(tmpl, log, labels)

        tid = [k for k, v in template_registry.items() if v == tmpl][0]
        vec = build_feature_vector(log, tid, parsed, template_registry)

        anomaly_model.add(vec)
        

        
    
    for log in logs:
        tmpl = log_to_template[log]
        labels = label_map.get(tmpl, [])
        parsed = extract_fields(tmpl, log, labels)

        tid = [k for k, v in template_registry.items() if v == tmpl][0]
        vec = build_feature_vector(log, tid, parsed, template_registry)

        
        score = anomaly_model.predict(vec)

        logger.info(json.dumps({
            "log": log,
            "template": tmpl,
            "parsed": parsed,
            "score": score,
            "is_anomaly": score < -0.5
        }, indent=2))


if __name__ == "__main__":
    main()
