"""Gloss extraction, ELAN alignment and the T2G checkpoint choice, on small made-up inputs."""
import json

import pytest

from lsc_slt.glosses import extract_raw, normalize
from lsc_slt.t2g import prepare_dataset

TIERS = ("Traducció", "Glossa mà activa", "Glossa mà passiva")


def _write_eaf(path, slots, annotations):
    """slots: {id: ms or None (no time)}; annotations: (tier, start slot, end slot, text)."""
    times = "".join(f'<TIME_SLOT TIME_SLOT_ID="{k}"' + ("/>" if v is None else f' TIME_VALUE="{v}"/>') for k, v in slots.items())
    tiers = "".join(f'<TIER TIER_ID="{t}">' + "".join(
        f'<ANNOTATION><ALIGNABLE_ANNOTATION ANNOTATION_ID="a{i}" TIME_SLOT_REF1="{a}" TIME_SLOT_REF2="{b}">'
        f"<ANNOTATION_VALUE>{text}</ANNOTATION_VALUE></ALIGNABLE_ANNOTATION></ANNOTATION>"
        for i, (tier, a, b, text) in enumerate(annotations) if tier == t) + "</TIER>" for t in TIERS)
    path.write_text(f"<ANNOTATION_DOCUMENT><TIME_ORDER>{times}</TIME_ORDER>{tiers}</ANNOTATION_DOCUMENT>", encoding="utf-8")


def test_normalize_reads_what_extract_raw_writes(tmp_path, monkeypatch):
    corpus, base = tmp_path / "corpus", tmp_path / "base"
    corpus.mkdir()
    _write_eaf(corpus / "a.eaf", {"t1": 0, "t2": 400}, [("Glossa mà activa", "t1", "t2", "IX-ull-1"),
                                                       ("Glossa mà passiva", "t1", "t2", "PRÈMER-7d")])
    monkeypatch.setattr(extract_raw, "LSC_UPF_DIR", str(corpus))
    for module in (extract_raw, normalize):
        monkeypatch.setattr(module, "BASE_DIR", str(base))
        module.main()
    maps = json.loads((base / "data/raw_to_clean_map.json").read_text(encoding="utf-8"))
    assert maps == {"IX-ull-1": "IX", "PRÈMER-7d": "PRÈMER"}

    before = (base / "data/raw_glosses.json").read_bytes()
    monkeypatch.setattr(extract_raw, "LSC_UPF_DIR", str(tmp_path / "missing"))        # a wrong path must not empty the list
    with pytest.raises(SystemExit, match="No glosses found"):
        extract_raw.main()
    assert (base / "data/raw_glosses.json").read_bytes() == before


def test_annotations_without_a_time_are_skipped(tmp_path):
    """The end of 'DOLOR' has no time. Read as 0 ms, its midpoint (1,000 ms) would fall into the first sentence."""
    _write_eaf(tmp_path / "a.eaf", {"t1": 100, "t2": 1500, "t3": 1600, "t4": 3000, "t5": 2000, "t6": None, "t7": 200, "t8": 2100},
               [("Traducció", "t1", "t2", "Hola."), ("Traducció", "t3", "t4", "Em fa mal."),
                ("Glossa mà activa", "t7", "t2", "HOLA"), ("Glossa mà activa", "t5", "t6", "DOLOR"),
                ("Glossa mà activa", "t8", "t4", "CAP")])
    (tmp_path / "map.json").write_text(json.dumps({g: g for g in ("HOLA", "DOLOR", "CAP")}), encoding="utf-8")
    prepare_dataset.prepare_dataset(tmp_path, tmp_path / "map.json", tmp_path / "out.jsonl")
    rows = [json.loads(line) for line in (tmp_path / "out.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["translation"]["lsc"] for r in rows] == ["HOLA", "CAP"]


def test_check_predictions_loads_the_best_checkpoint(tmp_path, monkeypatch):
    for name in ("torch", "transformers", "datasets", "evaluate", "sklearn"):
        pytest.importorskip(name)
    from lsc_slt.t2g import check_predictions

    class Loaded(Exception):
        pass

    def from_pretrained(path, *args, **kwargs):
        raise Loaded(str(path))

    root = tmp_path / "models/m2m_t2g"
    for step in (770, 1120):
        (root / f"checkpoint-{step}").mkdir(parents=True)
        (root / f"checkpoint-{step}/config.json").write_text("{}")
        (root / f"checkpoint-{step}/trainer_state.json").write_text(
            json.dumps({"best_model_checkpoint": "/elsewhere/m2m_t2g/checkpoint-770", "best_metric": 15.83}))
    (tmp_path / "data").mkdir()
    (tmp_path / "data/t2g_dataset.jsonl").write_text("".join(
        json.dumps({"translation": {"ca": f"frase {i}", "lsc": "IX"}, "metadata": {}}) + "\n" for i in range(20)))
    monkeypatch.setattr(check_predictions, "BASE_DIR", str(tmp_path))
    monkeypatch.setattr(check_predictions.AutoTokenizer, "from_pretrained", from_pretrained)
    with pytest.raises(Loaded, match="checkpoint-770$"):
        check_predictions.main()
