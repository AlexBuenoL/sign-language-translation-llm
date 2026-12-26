"""Loading data/t2g_dataset.jsonl and its 80/10/10 split as Hugging Face datasets (columns: ca, lsc)."""
import json

from datasets import Dataset

from lsc_slt.utils.splits import split_indices


def load_dataset(dataset_path):
    texts, glosses = [], []
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            texts.append(data["translation"]["ca"])
            glosses.append(data["translation"]["lsc"])
    return texts, glosses


def split_dataset(texts, glosses):
    """-> {"train", "validation", "test"} datasets of the deterministic split (utils.splits.split_indices)."""
    return {name: Dataset.from_dict({"ca": [texts[i] for i in ids], "lsc": [glosses[i] for i in ids]})
            for name, ids in zip(("train", "validation", "test"), split_indices(len(texts)))}
