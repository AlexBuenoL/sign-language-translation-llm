"""Dry run of synthetic/generate.py: built-in rows, a dummy T2G and real stitching in a temporary directory."""
from __future__ import annotations

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from lsc_slt.poses.keypoints import N_KP
from lsc_slt.stitching.config import StitchConfig
from lsc_slt.stitching.selection import choose_anchor
from lsc_slt.synthetic.generate import (
    build_bank,
    generate,
    id_num,
    load_inputs,
    sample_anchor,
    shard_rel_path,
    text_filter,
)

if TYPE_CHECKING:
    from lsc_slt.stitching.clip_bank import ClipBank

DRY_ROWS = [   # 6 valid sentences + 4 edge cases; ids span pose shards 000 and 001
    ("meddialog_0000003", "doctor", "I recommend taking paracetamol every eight hours.",
     "Et recomano que prenguis paracetamol cada vuit hores."),
    ("meddialog_0000005", "patient", "What should I do?", ""),                                        # empty
    ("meddialog_0000007", "patient", "Okay thank you doctor.", "okay thank you doctor."),             # ca == en
    ("meddialog_0000010", "patient", "I have had a headache and fever for three days.",
     "Tinc mal de cap i febre des de fa tres dies."),
    ("meddialog_0000011", "patient", "Thank you doctor.", "Gràcies doctor."),                         # 2 words
    ("meddialog_0000042", "doctor", "A blood test is needed to rule out an infection.",
     "Cal fer una analítica de sang per descartar una infecció."),                                   # -> OOV
    ("meddialog_0010007", "patient", "My daughter has a cough and a sore throat.",
     "La meva filla té tos i mal de coll."),                                                          # -> 2 lemmas
    ("meddialog_0010011", "doctor", "If the pain continues, go to the emergency room right away.",
     "Si el dolor continua, ves a urgències de seguida."),
    ("meddialog_0010020", "patient", "I have a headache and fever, for three days",
     "tinc MAL de cap i febre, des de fa tres dies"),                                                 # duplicate
    ("meddialog_0012345", "patient", "Can I take ibuprofen if I am pregnant?",
     "Puc prendre ibuprofè si estic embarassada?"),
]
DRY_KIND = {"meddialog_0000042": "oov", "meddialog_0010007": "few"}


class DummyT2G:
    """--dry_run stand-in for T2GDecoder: per id, 3-6 distinct in-vocabulary lemmas (whose train clips all have
    >= 8 frames, so the frame gate passes) as a lowercase string; 'oov' rows get 2 unknown tokens appended
    (coverage <= 0.75), 'few' rows only 2 lemmas."""
    dtype_name = "dry_run"

    def __init__(self, bank: ClipBank, seed: int):
        self.vocab = sorted(l for l, cs in bank.by_lemma.items()
                            if l in bank.clean_to_raw and min(c["num_frames"] for c in cs) >= 8)
        assert len(self.vocab) >= 10, "too few lemmas for the dry run"
        self.seed, self.n, self.seconds = seed, 0, 0.0

    def __call__(self, rows):
        out = []
        for r in rows:
            rng = np.random.default_rng([self.seed, 7, id_num(r["id"])])
            kind = DRY_KIND.get(r["id"])
            n = 2 if kind == "few" else int(rng.integers(3, 7))
            toks = [self.vocab[i] for i in rng.choice(len(self.vocab), n, replace=False)]
            if kind == "oov":
                toks += ["DRYRUN-OOV-A", "DRYRUN-OOV-B"]
            out.append(" ".join(toks).lower())
        self.n += len(rows)
        return out


def selftest_anchor(bank: ClipBank) -> None:
    """sample_anchor(): slack 1 is the best-signer rule, slack 0 reaches every signer."""
    lemmas = sorted(bank.by_lemma)[:6]
    for s in range(5):
        a, b = np.random.default_rng(s), np.random.default_rng(s)
        assert sample_anchor(lemmas, bank, a, 1.0) == choose_anchor(lemmas, bank, b), "slack 1 != existing rule"
    cov = Counter()
    for lemma in set(lemmas):
        cov.update(bank.any_signers[lemma])
    picks = {sample_anchor(lemmas, bank, np.random.default_rng(s), 0.0) for s in range(200)}
    assert picks == set(cov), (picks, set(cov))          # slack 0: every signer with a clip is reachable
    print(f"Anchor self-test OK (slack 1 == choose_anchor; slack 0 reaches all {len(cov)} signers)")


def dry_run(args: argparse.Namespace) -> None:
    """Three runs in a temporary directory: fresh, resumed from a truncated cache, and cut by --max_kept."""
    base = Path(args.base_dir)
    cfg = StitchConfig()
    print("DRY RUN: built-in rows, dummy T2G, real interp_butterworth stitching with synthetic skeletons for "
          "missing clip arrays; everything is written to a temporary directory.")
    bank, train_paths = build_bank(base, cfg, synthetic_missing=True)
    selftest_anchor(bank)
    want = {"ckpt": "dry_run", "num_beams": args.num_beams, "max_new_tokens": args.max_new_tokens}
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        shards = [tmp / "data" / f"meddialog_ca_shard_{i}_of_2.jsonl" for i in range(2)]
        for i, p in enumerate(shards):
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("".join(json.dumps({"id": rid, "row_idx": id_num(rid) // 8, "speaker": spk, "en": en,
                                             "ca": ca}, ensure_ascii=False) + "\n"
                                 for k, (rid, spk, en, ca) in enumerate(DRY_ROWS) if k % 2 == i), encoding="utf-8")
        rows, ftext = text_filter(load_inputs(shards), args)
        assert (ftext["input"], ftext["drop_empty"], ftext["drop_untranslated"], ftext["drop_length"],
                ftext["drop_duplicate_ca"], ftext["text_filtered"]) == (10, 1, 1, 1, 1, 6), dict(ftext)
        assert "meddialog_0000010" in {r["id"] for r in rows}, "dedup must keep the first id"
        rows2, _ = text_filter(load_inputs(shards[::-1]), args)
        assert [r["id"] for r in rows2] == [r["id"] for r in rows], "order must not depend on the shard order"
        print(f"Text filter OK: {dict(ftext)}")

        cache = tmp / "data" / "meddialog_t2g_cache.jsonl"
        man1, man2, man3 = (tmp / "data" / n for n in ("m1.json", "m2.json", "m3.json"))
        dummy = DummyT2G(bank, args.seed)
        fn = generate(args, rows, ftext, bank, train_paths, tmp, cache, lambda: dummy, want, man1)
        g = fn["gates"]
        assert g["t2g_processed"] == 6 and fn["t2g"]["decoded_this_run"] == 6, g
        assert g[f"drop_coverage_lt_{args.min_coverage}"] == 1 and g[f"drop_lemmas_lt_{args.min_glosses}"] == 1, g
        assert g["kept"] == 4, g
        out = json.loads(man1.read_text(encoding="utf-8"))
        shard_dirs = set()
        for r in out:
            arr = np.load(tmp / r["pose_path"])
            assert arr.shape == (r["num_frames"], N_KP, 3) and arr.dtype == np.float32 and np.isfinite(arr).all()
            assert args.min_frames <= r["num_frames"] <= args.max_frames
            assert r["split"] == "train" and r["sentence_idx"] == -id_num(r["id"]) and r["coverage"] >= args.min_coverage
            assert r["pose_path"] == shard_rel_path(r["id"])
            shard_dirs.add(Path(r["pose_path"]).parent.name)
        assert shard_dirs == {"shard_000", "shard_001"}, shard_dirs
        print(f"Run 1 OK: {len(out)} rows, shards {sorted(shard_dirs)}")

        with open(cache, "ab") as f:                       # simulate a job killed mid-write
            f.write(b'{"id": "meddialog_99')
        dummy.n = 0
        fn = generate(args, rows, ftext, bank, train_paths, tmp, cache, lambda: dummy, want, man2)
        assert fn["t2g"]["decoded_this_run"] == 0 and fn["t2g"]["cache_hits"] == 6 and dummy.n == 0, fn["t2g"]
        assert json.loads(man2.read_text(encoding="utf-8")) == out, "resume run is not identical"
        assert fn["kept"]["npy_written"] == 0, "identical arrays must not be rewritten"
        print("Run 2 OK: truncated cache repaired, 6/6 cache hits, identical manifest, 0 .npy rewritten")

        args3 = argparse.Namespace(**{**vars(args), "max_kept": 2})
        fn = generate(args3, rows, ftext, bank, train_paths, tmp, cache, lambda: dummy, want, man3)
        assert fn["gates"]["kept"] == 2 and fn["stop_reason"].startswith("max_kept"), fn["gates"]
        out3 = json.loads(man3.read_text(encoding="utf-8"))
        assert out3 == out[:2], "a --max_kept run must be a prefix of the unlimited run"
        print("Run 3 OK: --max_kept 2 stops after 2 kept rows (prefix of run 1)")

        bad = argparse.Namespace(**{**vars(args), "num_beams": args.num_beams + 1})
        try:
            generate(bad, rows, ftext, bank, train_paths, tmp, cache, lambda: dummy,
                     {**want, "num_beams": bad.num_beams}, man3)
            raise AssertionError("a cache built with other decoding settings must be rejected")
        except SystemExit as e:
            print(f"Cache-settings guard OK ({str(e)[:70]}...)")
    print(f"\nDry run OK ({bank.n_synthetic} synthetic clip arrays); nothing written under {base / 'data'}.")
