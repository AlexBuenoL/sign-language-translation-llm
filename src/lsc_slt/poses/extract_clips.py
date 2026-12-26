"""
Stage 3a: slice one video clip per raw gloss annotation of LSC-UPF and build
data/raw_gloss_to_clips.json (raw gloss -> list of clip metadata).

Usage (cluster):
    python -m lsc_slt.poses.extract_clips
Quick check without ffmpeg (parses .eaf, resolves videos, builds the manifest plan):
    python -m lsc_slt.poses.extract_clips --dry_run --data_dir data/sample_lsc_upf_data --base_dir .
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from lsc_slt.utils.paths import BASE_DIR
from lsc_slt.utils.splits import split_indices

DATA_DIR = f"{BASE_DIR}/data/lsc_upf_data"
VOCAB_DIR = f"{BASE_DIR}/data/lsc_upf_vocab"

TIER_ACTIVE = "Glossa mà activa"
TIER_PASSIVE = "Glossa mà passiva"
VIDEO_EXTS = (".mp4", ".mov")
MAX_DIRNAME_BYTES = 180


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def sanitize_dirname(raw_gloss: str) -> str:
    """Deterministic, injective, Linux-safe directory name for a raw gloss.

    Unicode letters/digits and '-', '_', '.' are kept; every other character
    (quotes, comma, slash, colon, space, '%', ...) is percent-encoded per UTF-8
    byte (e.g. '/' -> '%2F', '"' -> '%22'). A leading '.' is encoded too.
    Over-long names are truncated and suffixed with a SHA1 of the raw gloss.
    """
    out = []
    for i, ch in enumerate(raw_gloss):
        if (ch.isalnum() or ch in "-_.") and not (i == 0 and ch == "."):
            out.append(ch)
        else:
            out.extend(f"%{b:02X}" for b in ch.encode("utf-8"))
    name = "".join(out)
    if len(name.encode("utf-8")) > MAX_DIRNAME_BYTES:
        digest = hashlib.sha1(raw_gloss.encode("utf-8")).hexdigest()[:12]
        name = name.encode("utf-8")[:MAX_DIRNAME_BYTES].decode("utf-8", "ignore") + "~" + digest
    return name


def extract_time_slots(root: ET.Element) -> dict[str, int]:
    """Maps ELAN time slot IDs to integer milliseconds (skips unaligned slots)."""
    slots = {}
    for ts in root.iter("TIME_SLOT"):
        val = ts.attrib.get("TIME_VALUE")
        if val is not None:
            slots[ts.attrib.get("TIME_SLOT_ID")] = int(val)
    return slots


def extract_annotations(root: ET.Element, target_tier: str, time_slots: dict[str, int]) -> list[dict]:
    """ALIGNABLE_ANNOTATIONs of a tier, with id and real time boundaries."""
    anns = []
    for tier in root.iter("TIER"):
        if tier.attrib.get("TIER_ID") != target_tier:
            continue
        for ann in tier.iter("ALIGNABLE_ANNOTATION"):
            val_node = ann.find("ANNOTATION_VALUE")
            if val_node is None or not val_node.text or not val_node.text.strip():
                continue
            ts1, ts2 = ann.attrib.get("TIME_SLOT_REF1"), ann.attrib.get("TIME_SLOT_REF2")
            if ts1 not in time_slots or ts2 not in time_slots:
                continue
            anns.append({
                "annotation_id": ann.attrib.get("ANNOTATION_ID"),
                "tier": target_tier,
                "raw_gloss": val_node.text.strip(),
                "start_ms": time_slots[ts1],
                "end_ms": time_slots[ts2],
            })
    return anns


def resolve_video(eaf_path: Path, root: ET.Element) -> Path | None:
    """Find the video next to the .eaf, ignoring the hardcoded /Volumes/... prefix."""
    stems = []
    desc = root.find(".//MEDIA_DESCRIPTOR")
    if desc is not None:
        for attr in ("RELATIVE_MEDIA_URL", "MEDIA_URL"):
            url = desc.attrib.get(attr)
            if url:
                stems.append(Path(url.replace("\\", "/")).stem)
    stems.append(eaf_path.stem)

    siblings = {}
    for p in eaf_path.parent.iterdir():
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
            siblings[(p.stem.lower(), p.suffix.lower())] = p
    for stem in stems:
        for ext in VIDEO_EXTS:
            hit = siblings.get((stem.lower(), ext))
            if hit:
                return hit
    return None


def dedup_two_handed(active: list[dict], passive: list[dict]) -> list[dict]:
    """Drop passive annotations duplicating an overlapping active one with the same gloss."""
    by_gloss = defaultdict(list)
    for a in active:
        by_gloss[a["raw_gloss"]].append(a)
    kept = []
    for p in passive:
        dup = any(a["start_ms"] < p["end_ms"] and p["start_ms"] < a["end_ms"]
                  for a in by_gloss.get(p["raw_gloss"], []))
        if not dup:
            kept.append(p)
    return active + kept


def build_split_lookup(jsonl_path: str | Path) -> dict[str, list[tuple[int, int, str]]]:
    """Per-file list of (start_ms, end_ms, split) sentence spans, reproducing the
    80/10/10 train_test_split(random_state=42) of t2g/train_m2m.py (index-based,
    so it only depends on the number of lines in t2g_dataset.jsonl)."""
    if not Path(jsonl_path).exists():
        print(f"WARNING: {jsonl_path} not found; every clip gets split='unassigned'.")
        return {}
    metas = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            metas.append(json.loads(line)["metadata"])
    train_idx, val_idx, test_idx = split_indices(len(metas))
    split_of = {}
    for name, ids in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
        for i in ids:
            split_of[i] = name
    spans = defaultdict(list)
    for i, m in enumerate(metas):
        spans[m["file"]].append((m["start_ms"], m["end_ms"], split_of[i]))
    print(f"Split lookup: {len(train_idx)}/{len(val_idx)}/{len(test_idx)} sentences (train/val/test).")
    return spans


def assign_split(spans: dict[str, list[tuple[int, int, str]]], file_name: str, start_ms: int, end_ms: int) -> str:
    """Same rule as t2g/prepare_dataset.py: gloss midpoint inside a Traducció span."""
    mid = (start_ms + end_ms) / 2
    for s, e, split in spans.get(file_name, []):
        if s <= mid <= e:
            return split
    return "unassigned"


# --------------------------------------------------------------------------- #
# ffmpeg worker
# --------------------------------------------------------------------------- #
# Encoder -> quality args. Order = preference (libx264 first, then fallbacks).
ENCODERS = {
    "libx264": ["-c:v", "libx264", "-preset", "fast", "-crf", "18"],
    "libopenh264": ["-c:v", "libopenh264", "-b:v", "8M"],
    "libx265": ["-c:v", "libx265", "-preset", "fast", "-crf", "20"],
    "mpeg4": ["-c:v", "mpeg4", "-q:v", "2"],
}


def _encoder_works(enc):
    """Really try to encode one synthetic frame (the encoder list alone can be misleading)."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
           "-f", "lavfi", "-i", "color=c=black:s=64x64:d=0.1", "-frames:v", "1",
           *ENCODERS[enc], "-pix_fmt", "yuv420p", "-f", "null", "-"]
    return subprocess.run(cmd, capture_output=True, text=True).returncode == 0


def pick_encoder(requested: str | None = None) -> str:
    """Return the first encoder that actually works in the ffmpeg found in PATH."""
    path = shutil.which("ffmpeg")
    ver = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout.splitlines()
    print(f"ffmpeg: {path}\n  {ver[0] if ver else '?'}")
    candidates = [requested] if requested else list(ENCODERS)
    for c in candidates:
        if _encoder_works(c):
            return c
        print(f"  encoder {c}: not usable in this ffmpeg")
    sys.exit(f"No working encoder among {candidates} in {path}. If this is not the conda ffmpeg, "
             "activate the env (`which ffmpeg`); if it is, install a GPL build: "
             "`conda install -c conda-forge 'ffmpeg=*=gpl*' x264`.")


def cut_clip(job: tuple) -> tuple[str, bool, str]:
    """Re-encode [start_ms, end_ms] of a video (frame-accurate, no stream copy)."""
    video, out_path, start_ms, end_ms, overwrite, encoder = job
    out = Path(out_path)
    if out.exists() and out.stat().st_size > 0 and not overwrite:
        return out_path, True, "exists"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.mp4")
    # -ss before -i + re-encode => ffmpeg seeks, then decodes up to the exact
    # timestamp and discards pre-roll frames (accurate_seek), so cuts are not
    # keyframe-snapped. -t is the duration (end - start).
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
        "-ss", f"{start_ms / 1000:.3f}", "-i", str(video),
        "-t", f"{(end_ms - start_ms) / 1000:.3f}",
        *ENCODERS[encoder],
        "-pix_fmt", "yuv420p", "-threads", "1", "-an",
        "-movflags", "+faststart", "-y", str(tmp),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 or not tmp.exists() or tmp.stat().st_size == 0:
            return out_path, False, res.stderr.strip()[-300:] or "empty output"
        os.replace(tmp, out)
        return out_path, True, "ok"
    except Exception as e:  # noqa: BLE001
        return out_path, False, str(e)
    finally:
        if tmp.exists():
            tmp.unlink()


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=DATA_DIR)
    ap.add_argument("--base_dir", default=BASE_DIR,
                    help="Root of the repo mirror; clip_path in the manifest is relative to it.")
    ap.add_argument("--vocab_dir", default=None, help="Default: <base_dir>/data/lsc_upf_vocab")
    ap.add_argument("--workers", type=int,
                    default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--encoder", default=None, choices=list(ENCODERS),
                    help="Video encoder (default: libx264, auto-fallback to libopenh264/libx265/mpeg4).")
    ap.add_argument("--keep_unmapped", action="store_true",
                    help="Also extract glosses missing from raw_to_clean_map.json (default: skip + log).")
    ap.add_argument("--limit_files", type=int, default=None)
    ap.add_argument("--dry_run", action="store_true",
                    help="Parse + validate + build plan; no ffmpeg, no files written.")
    args = ap.parse_args()

    base = Path(args.base_dir)
    vocab_dir = Path(args.vocab_dir) if args.vocab_dir else base / "data" / "lsc_upf_vocab"
    raw_to_clean = json.loads((base / "data" / "raw_to_clean_map.json").read_text(encoding="utf-8"))
    spans = build_split_lookup(base / "data" / "t2g_dataset.jsonl")

    if not args.dry_run and shutil.which("ffmpeg") is None:
        sys.exit("ffmpeg not found in PATH (e.g. `module load ffmpeg` or conda install ffmpeg).")
    encoder = None if args.dry_run else pick_encoder(args.encoder)
    if encoder:
        print(f"Using video encoder: {encoder}")

    eaf_files = sorted(Path(args.data_dir).rglob("*.eaf"))
    if args.limit_files:
        eaf_files = eaf_files[: args.limit_files]
    print(f"Found {len(eaf_files)} .eaf files in {args.data_dir}")

    jobs, entries = [], []  # entries[i] = (raw_gloss, metadata) aligned with jobs[i]
    unmapped = defaultdict(int)
    n_invalid = n_dup = n_total = 0
    no_video = []
    dirname_owner = {}

    for i, eaf_path in enumerate(eaf_files):
        print(f"\rParsing {i + 1}/{len(eaf_files)}", end="", flush=True)
        try:
            root = ET.parse(eaf_path).getroot()
        except ET.ParseError:
            print(f"\nSkipping {eaf_path.name} - XML parsing error.")
            continue
        video = resolve_video(eaf_path, root)
        if video is None:
            no_video.append(eaf_path.name)
            continue

        slots = extract_time_slots(root)
        active = extract_annotations(root, TIER_ACTIVE, slots)
        passive = extract_annotations(root, TIER_PASSIVE, slots)
        n_total += len(active) + len(passive)
        merged = dedup_two_handed(active, passive)
        n_dup += len(active) + len(passive) - len(merged)

        for a in sorted(merged, key=lambda x: (x["start_ms"], x["end_ms"], x["annotation_id"])):
            if a["end_ms"] <= a["start_ms"]:
                n_invalid += 1
                continue
            raw = a["raw_gloss"]
            if raw not in raw_to_clean:
                unmapped[raw] += 1
                if not args.keep_unmapped:
                    continue
            dname = sanitize_dirname(raw)
            assert dirname_owner.setdefault(dname, raw) == raw, f"dirname collision: {raw!r} vs {dirname_owner[dname]!r}"
            clip_name = f"{eaf_path.stem}__{a['annotation_id']}__{a['start_ms']}_{a['end_ms']}.mp4"
            out_path = vocab_dir / dname / clip_name
            try:
                rel = out_path.relative_to(base).as_posix()
            except ValueError:
                rel = out_path.as_posix()
            jobs.append((str(video), str(out_path), a["start_ms"], a["end_ms"], args.overwrite, encoder))
            entries.append((raw, {
                "clip_path": rel,
                "source_eaf": eaf_path.name,
                "source_video": video.name,
                "annotation_id": a["annotation_id"],
                "tier": a["tier"],
                "start_ms": a["start_ms"],
                "end_ms": a["end_ms"],
                "duration_ms": a["end_ms"] - a["start_ms"],
                "split": assign_split(spans, eaf_path.name, a["start_ms"], a["end_ms"]),
            }))

    print(f"\nAnnotations read: {n_total} | two-handed duplicates dropped: {n_dup} | "
          f"invalid (end<=start): {n_invalid} | clips planned: {len(jobs)}")
    if no_video:
        print(f"WARNING: no .mp4/.mov found for {len(no_video)} .eaf files, e.g. {no_video[:5]}")
    if unmapped:
        print(f"WARNING: {len(unmapped)} raw glosses ({sum(unmapped.values())} annotations) "
              f"absent from raw_to_clean_map.json, e.g. {sorted(unmapped)[:10]}")

    # Sanity checks on the plan
    assert all(m["duration_ms"] > 0 and m["end_ms"] > m["start_ms"] for _, m in entries)
    assert len({m["clip_path"] for _, m in entries}) == len(entries), "duplicate clip paths"
    split_counts = defaultdict(int)
    for _, m in entries:
        split_counts[m["split"]] += 1
    print(f"Clips per split: {dict(split_counts)}")

    if args.dry_run:
        for (raw, m) in entries[:5]:
            print(f"  {raw!r} -> {m['clip_path']} ({m['duration_ms']} ms, {m['split']})")
        print("Dry run complete; nothing written.")
        return

    # Extraction
    failed = set()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(cut_clip, j): j[1] for j in jobs}
        for k, fut in enumerate(as_completed(futs), 1):
            out_path, ok, msg = fut.result()
            if not ok:
                failed.add(out_path)
                print(f"\nFAILED {out_path}: {msg}")
            if k % 50 == 0 or k == len(futs):
                print(f"\rExtracted {k}/{len(futs)} (failed: {len(failed)})", end="", flush=True)
    print()

    manifest = defaultdict(list)
    for raw, meta in entries:
        if str(base / meta["clip_path"]) in failed or (
                not Path(base / meta["clip_path"]).exists()):
            continue
        manifest[raw].append(meta)
    manifest = {k: manifest[k] for k in sorted(manifest)}

    out_json = base / "data" / "raw_gloss_to_clips.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    if unmapped:
        (base / "data" / "unmapped_clip_glosses.json").write_text(
            json.dumps(dict(sorted(unmapped.items())), ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Saved {sum(map(len, manifest.values()))} clips for {len(manifest)} raw glosses to {out_json}")
    if failed:
        print(f"{len(failed)} clips failed and were left out of the manifest.")


if __name__ == "__main__":
    main()
