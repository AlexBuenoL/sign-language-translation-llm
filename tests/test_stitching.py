"""Stitching: numerical self-tests and the dry runs on synthetic skeletons."""
import json

import pytest
from conftest import run_module

pytest.importorskip("scipy")
pytest.importorskip("sklearn")


def test_building_blocks():
    from lsc_slt.stitching.config import StitchConfig
    from lsc_slt.stitching.self_tests import self_tests
    self_tests(StitchConfig())


def test_evaluate_dry_run(base_dir):
    pytest.importorskip("matplotlib")
    pytest.importorskip("sacrebleu")
    run_module("lsc_slt.stitching.evaluate", "--dry_run", "--base_dir", ".", "--max_samples", "3", cwd=base_dir)
    rep = json.loads((base_dir / "logs/stitching_eval_report.dry_run.json").read_text(encoding="utf-8"))
    assert rep["config"]["n_val_sentences"] == 3


@pytest.mark.parametrize("flag", ["--own_clip_fallback", "--no-own_clip_fallback"])
def test_generate_train_dry_run(base_dir, flag):
    out = run_module("lsc_slt.stitching.generate_train", "--dry_run", "--base_dir", ".", flag, cwd=base_dir)
    assert "Dry run OK" in out and "Stitched 5/5" in out
    assert not list((base_dir / "data").rglob("*.npy")), "a dry run must not write arrays"
