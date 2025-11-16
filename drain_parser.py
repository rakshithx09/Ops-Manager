# drain_parser.py
import logging
import os
import json
from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig
from drain3.file_persistence import FilePersistence
from utils import simple_labeler_from_template, save_json
from tqdm import tqdm

logger = logging.getLogger("anomaly.drain")
logger.setLevel(logging.DEBUG)
ch = logging.StreamHandler()
ch.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
logger.addHandler(ch)

DRAIN_DIR = "drain_state"
DRAIN_FILE = os.path.join(DRAIN_DIR, "drain_state.bin")
TEMPLATES_FILE = "templates_registry.json"
DATASET = "logs_dataset.json"

os.makedirs(DRAIN_DIR, exist_ok=True)

def mine_templates(logs: list):
    cfg = TemplateMinerConfig()
    miner = TemplateMiner(
        persistence_handler=FilePersistence(DRAIN_FILE),
        config=cfg
    )

    templates = set()
    log_to_tmpl = {}

    logger.info("Adding %d logs to Drain", len(logs))

    for log in tqdm(logs):
        res = miner.add_log_message(log)
        tmpl = res.get("template_mined")
        if tmpl:
            templates.add(tmpl)
        log_to_tmpl[log] = tmpl

    templates = list(templates)
    registry = {f"T{i}": t for i, t in enumerate(templates)}

    label_map = {}
    for t in templates:
        label_map[t] = simple_labeler_from_template(t)

    logger.info("Mined %d templates", len(templates))

    save_json(TEMPLATES_FILE, {
        "registry": registry,
        "labels": label_map
    })

    return {"registry": registry, "labels": label_map, "log_to_tmpl": log_to_tmpl}


if __name__ == "__main__":
    # load dataset
    with open(DATASET, "r") as f:
        dataset = json.load(f)

    logs = [row["log"] for row in dataset]

    info = mine_templates(logs)
    print(f"Mined {len(info['registry'])} templates from dataset.")
