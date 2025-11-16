# utils.py
import re
import json
import os
import logging
from typing import Dict, List, Tuple, Optional

logger = logging.getLogger("anomaly.utils")
logger.setLevel(logging.DEBUG)
ch = logging.StreamHandler()
ch.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
logger.addHandler(ch)

LOG_LEVEL_MAP = {
    "DEBUG": 0,
    "INFO": 1,
    "WARN": 2,
    "WARNING": 2,
    "ERROR": 3,
    "CRITICAL": 4
}

NUMERIC_SLOTS = ["duration_ms", "retries"]  # fixed order for vector

def simple_labeler_from_template(template: str) -> List[str]:
    """
    Heuristic label assignment:
    - If template contains "ms" or "took <*>ms" => assign duration_ms to that placeholder
    - If contains "Retry" or "Retry <*>" => retries
    - If contains percent or 'rate' => percent_
    - Otherwise default var1, var2...
    Returns labels in placeholder order.
    """
    parts = template.split("<*>")
    labels = []
    for i in range(template.count("<*>")):
        left = parts[i]
        right = parts[i+1] if i+1 < len(parts) else ""
        joined = left + " " + right
        js = joined.lower()
        if "ms" in left.lower() or "ms" in right.lower() or "took" in js or "in " in js:
            labels.append("duration_ms")
            continue
        if "retry" in js or "retries" in js:
            labels.append("retries")
            continue
        if "%" in js or "rate" in js:
            labels.append("percent")
            continue
        if "user" in js or "username" in js or "for user" in js or "user=" in js:
            labels.append("user")
            continue
        labels.append(f"var{i+1}")
    logger.debug("Labeler: template=%r -> labels=%s", template, labels)
    return labels

def extract_fields(template: str, log: str, labels: List[str]) -> Dict[str, str]:
    """
    Robust extraction using anchoring -> search -> token fallback.
    Returns parsed dict (string values). Adds __match_mode for debugging.
    """
    # anchored approach (exact match with placeholders replaced by (.+?))
    escaped_template = re.escape(template)
    placeholder = re.escape("<*>")
    pattern_str = escaped_template.replace(placeholder, r"(.+?)")
    anchored = "^" + pattern_str + "$"
    try:
        prog = re.compile(anchored)
        m = prog.match(log)
        if m:
            vals = m.groups()
            parsed = { (labels[i] if i < len(labels) else f"var{i+1}") : v for i, v in enumerate(vals) }
            parsed["__match_mode"] = "anchored"
            return parsed
    except re.error:
        pass

    # search
    try:
        prog2 = re.compile(pattern_str)
        m2 = prog2.search(log)
        if m2:
            vals = m2.groups()
            parsed = { (labels[i] if i < len(labels) else f"var{i+1}") : v for i, v in enumerate(vals) }
            parsed["__match_mode"] = "search"
            return parsed
    except re.error:
        pass

    # relaxed numeric fallback
    numeric_group = r"(\d+(?:\.\d+)?)"
    parts = escaped_template.split(placeholder)
    reconstructed = ""
    for i, part in enumerate(parts):
        reconstructed += part
        if i < len(parts) - 1:
            reconstructed += numeric_group
    try:
        prog3 = re.compile("^" + reconstructed + "$")
        m3 = prog3.match(log)
        if m3:
            vals = m3.groups()
            parsed = { (labels[i] if i < len(labels) else f"var{i+1}") : v for i, v in enumerate(vals) }
            parsed["__match_mode"] = "relaxed_numeric"
            return parsed
    except re.error:
        pass

    # token fallback: find tokens surrounding <*> and pick substring heuristically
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

def numeric_slot_values(parsed: Dict[str, str]) -> List[float]:
    """
    Turn parsed fields into numeric slots [duration_ms, retries] in fixed order.
    If value missing -> 0.0
    """
    out = []
    for slot in NUMERIC_SLOTS:
        raw = parsed.get(slot, None)
        if raw is None:
            out.append(0.0)
        else:
            # find first number
            m = re.search(r"(\d+(?:\.\d+)?)", str(raw))
            if m:
                out.append(float(m.group(1)))
            else:
                out.append(0.0)
    return out

def log_level_number(log: str) -> int:
    # find a bracketed level or beginning token
    m = re.match(r"^\[([A-Z]+)\]", log)
    if m:
        lvl = m.group(1)
        return LOG_LEVEL_MAP.get(lvl, 1)
    # fallback lookups
    for k in LOG_LEVEL_MAP:
        if k in log:
            return LOG_LEVEL_MAP[k]
    return 1

def save_json(path: str, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)

def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
