"""Synthetic-data stage: dry runs of sentence preparation, translation prompts and generation."""
import pytest
from conftest import run_module


@pytest.mark.parametrize("module", ["prepare_sentences", "translate"])
def test_text_dry_runs(module, tmp_path):
    """Standard library only: no nltk / datasets / vllm needed."""
    run_module(f"lsc_slt.synthetic.{module}", "--dry_run", cwd=tmp_path, env={"HF_HUB_OFFLINE": "1"})


def test_generate_dry_run(base_dir):
    """Text filter, T2G cache + resume, gates, stitching, manifest and funnel (dummy T2G, temporary directory)."""
    pytest.importorskip("scipy")
    pytest.importorskip("sklearn")
    before = sorted(base_dir.rglob("*"))
    out = run_module("lsc_slt.synthetic.generate", "--dry_run", "--base_dir", ".", cwd=base_dir)
    assert "Dry run OK" in out and sorted(p for p in base_dir.rglob("*")) == before
