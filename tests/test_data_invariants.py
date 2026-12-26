"""The 80/10/10 split and the gloss normalization: every manifest, checkpoint and result depends on them."""
import hashlib
import json

import pytest
from conftest import DATA

from lsc_slt.glosses.normalize import build_stitching_maps, standardize_gloss

N_SENTENCES = 2790                  # lines of data/t2g_dataset.jsonl


def test_split_is_the_recorded_one():
    pytest.importorskip("sklearn")
    from lsc_slt.utils.splits import EXPECTED_SPLIT_SIZES, split_indices
    parts = split_indices(N_SENTENCES)
    assert [len(p) for p in parts] == list(EXPECTED_SPLIT_SIZES.values()) == [2232, 279, 279]
    assert sorted(i for p in parts for i in p) == list(range(N_SENTENCES))
    digest = hashlib.sha256(json.dumps(parts).encode()).hexdigest()
    assert digest == "90d03466960878d6c84ed4a1dc8a507885eb8c7dc93dd10eb8f27740d9b22c56"


@pytest.mark.parametrize("split, name", [("val", "val_gt_poses.json"), ("test", "test_gt_poses.json")])
def test_manifests_belong_to_their_split(split, name):
    pytest.importorskip("sklearn")
    from lsc_slt.utils.splits import load_t2g, split_indices
    if not (DATA / name).exists() or not (DATA / "t2g_dataset.jsonl").exists():
        pytest.skip("data/ manifests missing")
    metas = load_t2g(DATA / "t2g_dataset.jsonl")
    assert len(metas) == N_SENTENCES
    ids = set(dict(zip(("train", "val", "test"), split_indices(len(metas))))[split])
    rows = json.loads((DATA / name).read_text(encoding="utf-8"))
    assert len(rows) == 279 and {r["sentence_idx"] for r in rows} == ids
    assert all((r["ca"], r["lsc"]) == (metas[r["sentence_idx"]]["ca"], metas[r["sentence_idx"]]["lsc"]) for r in rows)


@pytest.mark.parametrize("raw, clean", [
    ('IX-ull-1', 'IX'),
    ('PRÈMER-7d', 'PRÈMER'),
    ('AUGMENTAR-0>7d', 'AUGMENTAR'),
    ('MES-5-rep', 'MES'),
    ('1DIR2-2-rep', 'DIR'),
    ('dc: A-L-C-A-N-T-A-R-A', 'ALCANTARA'),
    ('vocatilzar', 'VOCALITZAR'),
    ('TIROID', 'TIROIDE'),
    ('@DNI', 'DNI'),
    ('CL-2 "caiguda cabell"-rep', 'CAIGUDA-CABELL'),
    ('CL-B "cotxe bolcant"', 'CL-B-"COTXE-BOLCANT'),
    ('INFLAR-5d-testicle', 'INFLAR-TESTICLE'),
    ('IX-planta-del-peu-1', 'IX-PLANTA-DEL'),
    ('A-PUNT-TRENCAR-marxar', 'A-PUNT-TRENCAR-MARXAR'),
])
def test_standardize_gloss(raw, clean):
    assert standardize_gloss(raw) == clean


def test_gloss_maps_rebuild_byte_for_byte(tmp_path):
    names = ("raw_to_clean_map.json", "clean_to_raw_map.json")
    if not all((DATA / n).exists() for n in ("raw_glosses.json", *names)):
        pytest.skip("data/ gloss lists missing")
    build_stitching_maps(DATA / "raw_glosses.json", tmp_path)
    for n in names:
        assert (tmp_path / n).read_bytes() == (DATA / n).read_bytes(), n
