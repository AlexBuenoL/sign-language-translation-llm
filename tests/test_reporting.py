"""Thesis report on fake run directories: val-only selection, bootstrap, tables and figures."""
import pytest
from conftest import run_module


def test_thesis_report_dry_run(tmp_path):
    pytest.importorskip("sacrebleu")
    out = run_module("lsc_slt.reporting.thesis_report", "--dry_run", cwd=tmp_path)     # TMPDIR = tmp_path
    assert "DRY RUN OK" in out
    kept = tmp_path / "thesis_report_dry_out"
    assert (kept / "report.md").exists() and (kept / "tables/main_results.tex").exists()
