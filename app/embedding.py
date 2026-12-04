"""The one place text becomes vectors, so ingest and queries always match.

Runs all-MiniLM-L6-v2 on ONNX Runtime. The vectors match sentence-transformers', but
without PyTorch the service fits comfortably in Render free's 512 MB.
"""

import os
from functools import lru_cache
from threading import Lock

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
# The model's default of 256 would ignore the second half of an 1,800-char chunk.
MAX_TOKENS = 512
BATCH = 32

_lock = Lock()  # One batch at a time, so a burst of questions can't multiply memory use.


@lru_cache(maxsize=1)
def load() -> tuple[Tokenizer, ort.InferenceSession]:
    tokenizer = Tokenizer.from_file(hf_hub_download(MODEL_NAME, "tokenizer.json"))
    tokenizer.enable_truncation(MAX_TOKENS)
    tokenizer.enable_padding()
    options = ort.SessionOptions()
    options.intra_op_num_threads = int(os.environ.get("EMBED_THREADS", 0))  # 0: all cores.
    options.enable_cpu_mem_arena = False
    path = hf_hub_download(MODEL_NAME, "onnx/model.onnx")
    return tokenizer, ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])


def embed(texts: list[str]) -> np.ndarray:
    """Unit-length vectors, so a dot product is the cosine similarity."""
    with _lock:
        tokenizer, session = load()
        batches = []
        for i in range(0, len(texts), BATCH):
            encoded = tokenizer.encode_batch(texts[i : i + BATCH])
            mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
            ids = np.array([e.ids for e in encoded], dtype=np.int64)
            tokens = session.run(
                None,
                {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)},
            )[0]
            # Mean over the real tokens, ignoring padding.
            weights = mask[..., None].astype(np.float32)
            pooled = (tokens * weights).sum(axis=1) / weights.sum(axis=1)
            batches.append(pooled / np.linalg.norm(pooled, axis=1, keepdims=True))
        return np.concatenate(batches)


@lru_cache(maxsize=1024)  # About 1.5 MB when full.
def embed_question(question: str) -> np.ndarray:
    return embed([question])[0]
