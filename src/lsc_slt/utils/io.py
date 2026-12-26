"""Small file helpers shared by several stages."""
import json
from pathlib import Path


def load_json(path: str | Path) -> dict | list:
    """Parsed JSON file (UTF-8)."""
    return json.loads(Path(path).read_text(encoding="utf-8"))
