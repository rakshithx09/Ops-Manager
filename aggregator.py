# aggregator.py
import time
import re
from collections import defaultdict
from utils import extract_fields, numeric_slot_values, log_level_number

WINDOW_SEC = 300  # 5 minutes

class CostAggregator:
    def __init__(self):
        self.windows = defaultdict(list)

    def _bucket(self, ts: float):
        return int(ts // WINDOW_SEC) * WINDOW_SEC

    def add(self, tenant, template_id, template, log, labels, ts=None):
        ts = ts or time.time()
        bucket = self._bucket(ts)
        parsed = extract_fields(template, log, labels)
        duration, retries = numeric_slot_values(parsed)
        lvl = log_level_number(log)

        self.windows[(tenant, template_id, bucket)].append({
            "duration": duration,
            "retries": retries,
            "level": lvl
        })

    def flush(self):
        """Return aggregated cost metrics per window"""
        results = []

        for (tenant, tid, bucket), rows in self.windows.items():
            n = len(rows)
            if n == 0:
                continue

            durations = [r["duration"] for r in rows if r["duration"] > 0]
            retries = [r["retries"] for r in rows]
            errors = sum(1 for r in rows if r["level"] >= 3)

            results.append({
                "tenant": tenant,
                "template_id": tid,
                "window": bucket,
                "count": n,
                "avg_duration": sum(durations) / len(durations) if durations else 0.0,
                "p95_duration": sorted(durations)[int(0.95 * len(durations))] if durations else 0.0,
                "retry_rate": sum(1 for r in retries if r > 0) / n,
                "error_rate": errors / n
            })

        self.windows.clear()
        return results
