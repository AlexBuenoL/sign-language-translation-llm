"""The runs that enter the report, and a reader for one run directory."""
import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np

BASELINE = "baseline_qwen_st2"
CONTROL = "q07_1.5b_conv_rel_real_up22"
JOINT50K = "q07_1.5b_conv_rel_meddialog50k_joint"
PRE50K = "q07_1.5b_conv_rel_meddialog50k_pretrain"
FT50K = "q07_1.5b_conv_rel_meddialog50k_ft"
FT50K_SEEDS = [FT50K, FT50K + "_seed43", FT50K + "_seed44"]
SWEEP = {k: f"q07_1.5b_conv_rel_md50k_up{k}" for k in (1, 2, 5, 10, 20)}
# (label, synthetic rows or None = all, Stage-1 run, Stage-2 run)  -- slurm/s2t/full_stage1.sh / slurm/s2t/full_stage2.sh
SCALING = [("50k", 50000, "full_s1_md50k", "full_s2_md50k"), ("100k", 100000, "full_s1_md100k", "full_s2_md100k"),
           ("200k", 200000, "full_s1_md200k", "full_s2_md200k"), ("400k", 400000, "full_s1_md400k", "full_s2_md400k"),
           ("all", None, "full_s1_mdall", "full_s2_mdall")]
FULL_S1 = "full_s1_mdall"
MILESTONES = [("samples_100000", "full_s2_mdall_s100k"), ("samples_200000", "full_s2_mdall_s200k"),
              ("samples_400000", "full_s2_mdall_s400k"), ("samples_800000", "full_s2_mdall_s800k"),
              ("epoch_1", "full_s2_mdall_ep1"), ("samples_1600000", "full_s2_mdall_s1600k"),
              ("epoch_2", "full_s2_mdall_ep2"), ("samples_2400000", "full_s2_mdall_s2400k"),
              ("epoch_3", "full_s2_mdall_ep3"), ("samples_3200000", "full_s2_mdall_s3200k"),
              ("epoch_4", "full_s2_mdall_ep4")]
LEGACY = "full_s2_legacy50k"
CANDIDATES = [s2 for _, _, _, s2 in SCALING] + [r for _, r in MILESTONES] + [LEGACY]
FUNNELS = ["data/meddialog_stitched.funnel.json", "data/meddialog_stitched_50k.funnel.json"]


def read_json(p: str | Path) -> dict | list | None:
    """Parsed JSON file, or None if it does not exist."""
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def read_jsonl(p: str | Path) -> list[dict]:
    """Rows of a JSON-lines file ([] if it does not exist)."""
    p = Path(p)
    if not p.exists():
        return []
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


class Run:
    """One models/<name>/ directory: results.json (plain beam), decoding_grid.json (val-selected decoding),
    train_log.jsonl, train_done.json, s2t_config.json, train_composition.json, predictions."""

    def __init__(self, base: str | Path, name: str):
        self.name, self.dir = name, Path(base) / "models" / name
        self.results = read_json(self.dir / "results.json")
        self.grid = read_json(self.dir / "decoding_grid.json")
        self.log = read_jsonl(self.dir / "train_log.jsonl")
        self.done = read_json(self.dir / "train_done.json")
        self.config = read_json(self.dir / "s2t_config.json")
        self.comp = read_json(self.dir / "train_composition.json")

    @property
    def ok(self) -> bool:
        """True if the run has been evaluated (results.json or decoding_grid.json)."""
        return bool(self.results or self.grid)

    def _grid_cfg(self, name):
        return next((c for c in (self.grid or {}).get("configs", []) if c["name"] == name), None)

    def decoding(self, which: str = "sel") -> tuple[str, dict | None]:
        """-> (decoding name, config dict | None). sel = the val-selected setting; plain = 'base'."""
        if self.grid:
            name = self.grid["selected"] if which == "sel" else "base"
            return name, self._grid_cfg(name)
        return "base", None

    def metrics(self, split: str, which: str = "sel") -> dict | None:
        """Metrics of one split with the val-selected ('sel') or the plain ('plain') decoding; None if missing."""
        name, cfg = self.decoding(which)
        if cfg and split in cfg:
            m = dict(cfg[split])
            if self.grid.get("loss", {}).get(split) is not None:
                m["loss"] = self.grid["loss"][split]
            return {**m, "decoding": name}
        if self.results and split in self.results:
            return {**self.results[split], "decoding": "base (results.json)"}
        return None

    def predictions(self, split: str, which: str = "sel") -> tuple[list[dict] | None, str | None]:
        """(prediction rows, file name) of one split, or (None, None)."""
        nb = (self.grid or self.results or {}).get("num_beams", 5)
        name, cfg = self.decoding(which)
        files = ([f"{split}_predictions_beam{nb}_dec-{name}.jsonl"] if cfg else []) + [f"{split}_predictions_beam{nb}.jsonl"]
        for f in files:
            rows = read_jsonl(self.dir / f)
            if rows:
                return rows, f
        return None, None

    @property
    def init_from(self) -> str | None:
        """Stage-1 checkpoint that the run started from (--init_from)."""
        return (self.config or {}).get("init_from")


def get(m: dict | None, k: str, nd: int = 2) -> float | None:
    """Rounded metric k, or None if the metrics or the value are missing."""
    return None if m is None or m.get(k) is None else round(float(m[k]), nd)


def fmt(v: object, nd: int = 2) -> str:
    """Table cell: '-' for None, floats with nd decimals."""
    return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def mean_sd(vals: Iterable[float | None]) -> tuple[float | None, float | None, int]:
    """(mean, sample standard deviation or None for a single value, n) of the values that are not None."""
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None, 0
    return float(np.mean(vals)), (float(np.std(vals, ddof=1)) if len(vals) > 1 else None), len(vals)


def fmt_msd(m: float | None, s: float | None, n: int, nd: int = 2) -> str:
    """Table cell 'mean ± sd (n=...)'."""
    if m is None:
        return "-"
    return f"{m:.{nd}f} ± {s:.{nd}f} (n={n})" if s is not None else f"{m:.{nd}f} (n={n})"
