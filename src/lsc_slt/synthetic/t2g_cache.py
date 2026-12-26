"""T2G predictions for the synthetic sentences: append-only JSONL cache (resumable by id) and the batched decoder."""
import argparse
import json
import sys
import time
from pathlib import Path
from types import ModuleType

import numpy as np

from lsc_slt.t2g.inference import T2G
from lsc_slt.utils.io import load_json

CACHE_KEYS = ("ckpt", "num_beams", "max_new_tokens")   # decoding settings a cache is only valid for
HALF_CHECK_N = 32                                       # sentences decoded in fp32 vs. half once, as a sanity check


def read_cache(path: Path) -> dict[str, dict]:
    """id -> record (the last line wins for a repeated id). A truncated/corrupt tail (job killed mid-write) is cut
    off the file, as in synthetic/translate.py's read_done_ids."""
    cache = {}
    if not path.exists():
        return cache
    good = 0
    with open(path, "rb") as f:
        for raw in f:
            try:
                rec = json.loads(raw.decode("utf-8"))
                assert raw.endswith(b"\n")
                cache[rec["id"]] = rec
            except (ValueError, AssertionError, KeyError, TypeError):
                break
            good += len(raw)
    size = path.stat().st_size
    if good != size:
        print(f"Repairing {path}: truncating {size - good} trailing bytes")
        with open(path, "r+b") as f:
            f.truncate(good)
    return cache


def check_cache_meta(meta_path: Path, want: dict, cache_nonempty: bool) -> None:
    """Exit if the cache was decoded with another checkpoint / beam size / length limit."""
    if meta_path.exists():
        have = load_json(meta_path)
        bad = {k: {"cache": have.get(k), "now": want[k]} for k in CACHE_KEYS if have.get(k) != want[k]}
        if bad:
            sys.exit(f"T2G cache {meta_path} was built with other decoding settings: {bad}. "
                     f"Pass a new --t2g_cache path (or delete the cache) to decode again.")
    elif cache_nonempty:
        print(f"WARNING: cache without {meta_path.name}; assuming it was decoded with {want}")


def ensure_cache_meta(meta_path: Path, want: dict, dtype: str) -> None:
    """Record the decoding settings next to a new cache; warn if an existing one used another dtype."""
    if meta_path.exists():
        have = load_json(meta_path).get("dtype")
        if have != dtype:
            print(f"WARNING: the cache was started with dtype {have}, this run decodes with {dtype}")
        return
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps({**want, "dtype": dtype, "created": time.strftime("%Y-%m-%d %H:%M:%S")},
                                    ensure_ascii=False, indent=2), encoding="utf-8")


def resolve_dtype(name: str, torch: ModuleType, device: str) -> str:
    """--dtype -> 'bf16', 'fp16' or 'fp32' for this device."""
    if not str(device).startswith("cuda"):
        if name not in ("auto", "fp32"):
            print(f"WARNING: --dtype {name} on {device}; using fp32")
        return "fp32"
    if name == "auto":       # compute capability >= 8 (Ampere+) for native bf16; V100/T4 -> fp16
        return "bf16" if torch.cuda.get_device_capability()[0] >= 8 else "fp16"
    return name


class T2GDecoder:
    """Batched M2M100 T2G (t2g.inference.T2G: src_lang 'ca', forced BOS '__lsc__') in half precision, length-sorted
    batches. rows -> raw decoded (lowercase) gloss strings, in input order."""

    def __init__(self, ckpt: str | Path, args: argparse.Namespace):
        import torch
        self.torch = torch
        self.t2g = T2G(ckpt, num_beams=args.num_beams, batch_size=args.batch_size,
                          max_new_tokens=args.max_new_tokens)
        self.dtype_name = resolve_dtype(args.dtype, torch, self.t2g.device)
        self._check_pending = self.dtype_name != "fp32"
        self.n, self.seconds = 0, 0.0
        print(f"T2G dtype {self.dtype_name}, batch_size {args.batch_size}, num_beams {args.num_beams}, "
              f"max_new_tokens {args.max_new_tokens}")

    def _half_check(self, texts):
        """Decode a few sentences in fp32, cast the model to half precision, decode again, report agreement."""
        ref = self.t2g.translate(texts)
        dtype = {"fp16": self.torch.float16, "bf16": self.torch.bfloat16}[self.dtype_name]
        self.t2g.model.to(dtype)
        half = self.t2g.translate(texts)
        agree = float(np.mean([a == b for a, b in zip(ref, half)]))
        print(f"T2G {self.dtype_name} vs fp32 on {len(texts)} sentences: {agree:.0%} identical outputs")
        if agree < 0.8:
            print("WARNING: low half-precision agreement; consider --dtype fp32")
        self._check_pending = False

    def __call__(self, rows):
        texts = [r["ca"] for r in rows]
        if self._check_pending:
            self._half_check(texts[:HALF_CHECK_N])
        order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))   # longest first: OOM shows up early
        t0 = time.time()
        dec = self.t2g.translate([texts[i] for i in order])
        self.seconds += time.time() - t0
        self.n += len(texts)
        out = [None] * len(texts)
        for j, i in enumerate(order):
            out[i] = dec[j]
        return out
