"""The deterministic 80/10/10 LSC-UPF split shared by every stage, and the reader of data/t2g_dataset.jsonl.

The split depends only on the number of lines of t2g_dataset.jsonl (random_state=42), and line i is sentence i in every
manifest. Regenerating or re-ordering that file changes the split, so checkpoints and results would no longer match it.
"""
import json
from pathlib import Path

EXPECTED_SPLIT_SIZES = {"train": 2232, "val": 279, "test": 279}


def load_t2g(jsonl_path: str | Path) -> list[dict]:
    """Metadata (file, start_ms, end_ms) + ca + lsc of every sentence, in file order (list index = sentence_idx)."""
    metas = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            metas.append({**d["metadata"], "ca": d["translation"]["ca"], "lsc": d["translation"]["lsc"]})
    return metas

def split_indices(n: int) -> tuple[list[int], list[int], list[int]]:
    """Identical to t2g/train_m2m.py: 80/10/10 via two train_test_split(random_state=42)."""
    from sklearn.model_selection import train_test_split
    idx = list(range(n))
    train, rest = train_test_split(idx, test_size=0.2, random_state=42)
    val, test = train_test_split(rest, test_size=0.5, random_state=42)
    return train, val, test
