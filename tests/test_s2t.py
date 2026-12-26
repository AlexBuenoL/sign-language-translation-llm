"""Sign2Text: full dry runs with a tiny random backbone, the sweep grid and the run summary (all on CPU).

The dry run covers shapes, masks, loss masking, standardization, checkpoint round trip, dataset composition,
two-stage training, milestones, bit-identical resume, evaluation and the decoding grid.
"""
import pytest
from conftest import run_module

TOKENIZERS = {"qwen": "Qwen/Qwen2.5-3B-Instruct", "byt5": "google/byt5-base"}


def _need_tokenizer(backbone):
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("peft")
    try:
        transformers.AutoTokenizer.from_pretrained(TOKENIZERS[backbone])
    except Exception as e:                    # noqa: BLE001  offline and not cached
        pytest.skip(f"tokenizer {TOKENIZERS[backbone]} not available: {type(e).__name__}")


@pytest.mark.parametrize("backbone", ["qwen", "byt5"])
def test_dry_run(backbone, tmp_path):
    pytest.importorskip("torch")
    _need_tokenizer(backbone)
    out = run_module("lsc_slt.s2t.train", "--dry_run", "--backbone", backbone, cwd=tmp_path)
    assert f"DRY RUN OK ({backbone}" in out
    assert "bit-identical" in out and "s2t/evaluate.py ok" in out


def test_selection_and_loop_diagnostics():
    from lsc_slt.s2t.metrics import SELECT_KEYS, is_looped
    a, b = {"bleu": 5.0, "chrf": 20.0, "loss": 2.0}, {"bleu": 4.0, "chrf": 21.0, "loss": 1.9}
    assert SELECT_KEYS["bleu"](a) > SELECT_KEYS["bleu"](b)
    assert SELECT_KEYS["chrf"](b) > SELECT_KEYS["chrf"](a) and SELECT_KEYS["loss"](b) > SELECT_KEYS["loss"](a)
    assert is_looped("Sí, sí, sí, sí, sí.") and not is_looped("Et fa mal el cap des de fa tres dies?")


def test_training_order_resumes_mid_epoch():
    """The order of an epoch depends only on (seed, epoch); a resumed epoch is the tail of the full one."""
    pytest.importorskip("torch")
    from lsc_slt.s2t.loaders import EpochSampler
    full = list(EpochSampler(100, seed=42, epoch=3))
    assert sorted(full) == list(range(100)) and list(EpochSampler(100, seed=42, epoch=3, start=37)) == full[37:]
    assert full[:8] == [20, 9, 39, 8, 15, 25, 33, 87]          # recorded: changing it changes every run


def test_sweep_grid_parses(tmp_path):
    pytest.importorskip("torch")
    assert "25 grid entries parse" in run_module("lsc_slt.s2t.sweep", "--base_dir", ".", "check", cwd=tmp_path)


def test_sweep_submits_the_wrapper(tmp_path):
    out = run_module("lsc_slt.s2t.sweep", "--base_dir", ".", "submit", "--print", cwd=tmp_path)
    assert "sbatch --array=0,1,2" in out and "slurm/s2t/sweep.sh" in out


def test_sweep_selects_entries_by_name(tmp_path):
    """--only takes ids and names in any order; an entry named twice is submitted once."""
    out = run_module("lsc_slt.s2t.sweep", "--base_dir", ".", "submit", "--print", "--only", "b03,b01,b01_paper", cwd=tmp_path)
    assert "sbatch --array=0,2%1 " in out
    done = tmp_path / "models/sweep/b01_paper"
    done.mkdir(parents=True)
    (done / "results.json").write_text("{}")
    out = run_module("lsc_slt.s2t.sweep", "--base_dir", ".", "run", "--name", "b01", cwd=tmp_path)
    assert "b01_paper: results.json exists -> skipped" in out


def test_summarize_dry_run(tmp_path):
    run_module("lsc_slt.s2t.summarize", "--dry_run", cwd=tmp_path)
