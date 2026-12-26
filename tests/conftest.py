"""Shared helpers: run entry points as `python -m <stage>.<module>` in a temporary working directory.

The tests never write into data/, models/, logs/ or reports/ of the repository. Tests that need the JSON manifests
in data/ or the Hugging Face tokenizers are skipped when those are missing (e.g. on a fresh clone without network).
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"
MANIFESTS = ("raw_gloss_to_poses.json", "clean_to_raw_map.json", "raw_to_clean_map.json", "t2g_dataset.jsonl",
             "val_gt_poses.json")


def run_module(module, *args, cwd, env=None):
    """`python -m module *args` with src/ on the path; fails the test with the program's output on a non-zero exit."""
    full_env = {**os.environ, "PYTHONPATH": str(REPO / "src"), "PYTHONDONTWRITEBYTECODE": "1", "TMPDIR": str(cwd),
                "TOKENIZERS_PARALLELISM": "false", **(env or {})}
    r = subprocess.run([sys.executable, "-m", module, *map(str, args)], cwd=cwd, env=full_env, text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert r.returncode == 0, f"{module} exited with {r.returncode}\n{r.stdout[-6000:]}"
    return r.stdout


@pytest.fixture
def base_dir(tmp_path):
    """Temporary --base_dir holding copies of the stitching manifests."""
    missing = [m for m in MANIFESTS if not (DATA / m).exists()]
    if missing:
        pytest.skip(f"data/ manifests missing: {', '.join(missing)}")
    (tmp_path / "data").mkdir()
    for m in MANIFESTS:
        shutil.copy(DATA / m, tmp_path / "data" / m)
    return tmp_path


@pytest.fixture
def sample_base(base_dir):
    """base_dir + the sample LSC-UPF recordings and the clip manifest (pose stage)."""
    sample, clips = DATA / "sample_lsc_upf_data", DATA / "raw_gloss_to_clips.json"
    if not sample.is_dir() or not clips.exists():
        pytest.skip("data/sample_lsc_upf_data or data/raw_gloss_to_clips.json missing")
    (base_dir / "data/sample_lsc_upf_data").symlink_to(sample)
    shutil.copy(clips, base_dir / "data")
    return base_dir
