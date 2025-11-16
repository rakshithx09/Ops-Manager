# embedder.py
import logging
import numpy as np
import os
import torch
from transformers import AutoTokenizer, AutoModel

logger = logging.getLogger("anomaly.embedder")
logger.setLevel(logging.DEBUG)
ch = logging.StreamHandler()
ch.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
logger.addHandler(ch)

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

class TextEmbedder:
    def __init__(self, model_name: str = EMBED_MODEL, device: str = None):
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("Loading embedding model %s on %s", model_name, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

    def embed(self, text: str) -> np.ndarray:
        # tokenization and mean pooling of last hidden state
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=256)
        for k,v in inputs.items():
            inputs[k] = v.to(self.device)
        with torch.no_grad():
            out = self.model(**inputs)
            last = out.last_hidden_state  # (1, seq_len, dim)
            emb = last.mean(dim=1).squeeze().cpu().numpy()
        return emb.astype(np.float32)
