"""Imports, command lines and SLURM wrappers."""
import argparse
import dataclasses
import importlib
import json
import re
import runpy
import subprocess
import sys

import pytest
from conftest import REPO

SRC = REPO / "src"
MODULES = sorted(".".join(p.relative_to(SRC).with_suffix("").parts) for p in SRC.rglob("*.py") if p.name != "__init__.py")
WRAPPERS = sorted((REPO / "slurm").rglob("*.sh"))
GOLDEN = json.loads((REPO / "tests/golden/cli.json").read_text(encoding="utf-8"))
OPTIONAL = {"torch", "transformers", "peft", "datasets", "evaluate", "sklearn", "scipy", "matplotlib", "sacrebleu"}


@pytest.mark.parametrize("module", MODULES)
def test_import(module):
    try:
        importlib.import_module(module)
    except ModuleNotFoundError as e:
        if (e.name or "").split(".")[0] not in OPTIONAL:
            raise
        pytest.skip(f"optional dependency {e.name} not installed")


def test_login_node_modules_are_light():
    """sweep / summarize run on the login node, translate in env-vllm: no torch (or numpy) at import."""
    code = ("import sys, lsc_slt.s2t.sweep, lsc_slt.s2t.summarize, lsc_slt.synthetic.translate, "
            "lsc_slt.synthetic.prepare_sentences; print([m for m in ('torch', 'numpy', 'transformers') if m in sys.modules])")
    out = subprocess.run([sys.executable, "-c", code], cwd=SRC, capture_output=True, text=True)
    assert out.stdout.strip() == "[]", out.stdout + out.stderr


class _Parsed(Exception):
    pass


def _describe(parser):
    def one(a):
        sub = isinstance(a, argparse._SubParsersAction)
        return {"dest": a.dest, "opts": list(a.option_strings), "cls": type(a).__name__, "default": repr(a.default),
                "nargs": repr(a.nargs), "type": getattr(a.type, "__name__", repr(a.type)), "required": a.required,
                "choices": {k: _describe(p) for k, p in a.choices.items()} if sub
                else None if a.choices is None else list(a.choices)}
    return [one(a) for a in parser._actions]


@pytest.mark.parametrize("module", sorted(GOLDEN))
def test_cli_flags_and_defaults(module, monkeypatch):
    """Flags, defaults, types and choices equal the recorded ones (tests/golden/cli.json, taken from the original
    scripts). After an intended CLI change, update that file."""
    found = {}

    def capture(self, args=None, namespace=None):
        found["cli"] = _describe(self)
        raise _Parsed

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", capture)
    monkeypatch.setattr(sys, "argv", [module])
    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)
    monkeypatch.delitem(sys.modules, module, raising=False)
    try:
        runpy.run_module(module, run_name="__main__", alter_sys=False)
    except _Parsed:
        pass
    except ModuleNotFoundError as e:
        pytest.skip(f"optional dependency {e.name} not installed")
    drop = ("workers",)                       # default = number of CPUs of the machine
    got, want = ([a for a in c if a["dest"] not in drop] for c in (found["cli"], GOLDEN[module]))
    assert got == want


def test_resolved_settings():
    """Settings that are only complete after parsing: the trainer's per-backbone defaults, every sweep entry, the
    stitching configuration and the decoding grid (tests/golden/settings.json, taken from the original scripts)."""
    for name in ("torch", "transformers", "scipy"):
        pytest.importorskip(name)
    from lsc_slt.s2t import evaluate, sweep
    from lsc_slt.s2t.args import parse_args
    from lsc_slt.stitching.config import StitchConfig

    def resolved(argv):
        return json.loads(json.dumps(vars(parse_args(argv)), default=str))

    want = json.loads((REPO / "tests/golden/settings.json").read_text(encoding="utf-8"))
    assert dataclasses.asdict(StitchConfig()) == want["stitch_config"]
    assert [list(t) for t in evaluate.DECODING_GRID] == want["decoding_grid"]
    for backbone, settings in want["trainer"].items():
        assert resolved(["--backbone", backbone]) == settings
    assert [e["name"] for e in sweep.GRID] == list(want["sweep"])          # the position is the SLURM array index
    for entry in sweep.GRID:
        diff = want["sweep"][entry["name"]]
        assert resolved(sweep.build_train_argv(entry, "/base", 42)) == {**want["trainer"][diff["backbone"]], **diff}


@pytest.mark.parametrize("path", WRAPPERS, ids=lambda p: str(p.relative_to(REPO / "slurm")))
def test_slurm_wrapper(path):
    """Valid bash, an #SBATCH header, src/ on PYTHONPATH, and only existing modules."""
    text = path.read_text(encoding="utf-8")
    subprocess.run(["bash", "-n", str(path)], check=True)
    assert "#SBATCH" in text and 'export PYTHONPATH="$PWD/src' in text
    called = set(re.findall(r"-m (lsc_slt[\w.]*)", text))
    assert called and called <= set(MODULES), called - set(MODULES)
    if "conda activate env-slt" in text:
        assert "export PYTHONNOUSERSITE=1" in text
