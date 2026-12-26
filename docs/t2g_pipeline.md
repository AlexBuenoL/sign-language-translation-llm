# Stage 1–3: Gloss Cleaning & Text-to-Gloss (T2G) Pipeline [DONE]
> Code paths are relative to `src/lsc_slt/`. Run `python -m lsc_slt...` commands from the repo root with
> `export PYTHONPATH=src` (the `slurm/` wrappers set it) or after `pip install -e .`.

## Corpus & Data Schema
- **Source:** LSC-UPF ELAN `.eaf` files (2,793 sentence pairs).
- **SLURM commands:**
  ```bash
  sbatch slurm/t2g/train_m2m.sh        # -> logs/m2m_training_<jobid>.out
  sbatch slurm/t2g/train_byt5.sh       # -> logs/byt5_training_<jobid>.out
  sbatch slurm/t2g/check_predictions.sh   # -> logs/m2m_preds_<jobid>.out
  ```
- **Dataset format (`data/t2g_dataset.jsonl`)**:
  ```json
  {"translation": {"ca": "...", "lsc": "..."}, "metadata": {"file": "BSC_T2_OTO_00002_EB_20250418.eaf", "start_ms": 480, "end_ms": 5560}}
  ```

## Script Breakdown & Invariants
1. `glosses/extract_raw.py`: Walks `.eaf` files and extracts unique raw gloss strings from tiers `Glossa mà activa` and `Glossa mà passiva` -> `data/raw_glosses.json`.
2. `glosses/normalize.py`: Normalizes raw glosses via `standardize_gloss()` and outputs `data/raw_to_clean_map.json` and `data/clean_to_raw_map.json` (1 clean lemma -> list of raw corpus variants).
  - **Strict normalization order**: `DC` dactylology prefix -> quoted text -> `@`/`METÀFORA`/`NP`/`SN` prefixes -> directional-verb person digits (skipped for `IX*` pointing glosses) -> `G-` gesture marker -> spelled-out letters (`A-N-N-A` -> `ANNA`) → fixed-point loop stripping transitions, handshape codes, and body-location suffixes -> `CORRECTIONS` typo table -> trailing `<digit>[letter]` cleanup.
3. `t2g/prepare_dataset.py`: Aligns glosses whose temporal midpoint falls inside a `Traducció` sentence span, merges active/passive hand glosses chronologically, maps to clean lemmas (dropping unmapped tokens), and deduplicates consecutive identical glosses (two-handed symmetric signs).
4. `t2g/train_m2m.py` **(Primary T2G Model)**:
  - Model: `facebook/m2m100_418M` with added special token `__lsc__`, resized & re-tied embeddings, and `forced_bos_token_id = __lsc__`.
  - Targets are **lowercased** during tokenization (`max_length=128`) to leverage M2M100's Catalan SentencePiece subwords; uppercase predictions at inference.
  - Split: 80/10/10 via two `train_test_split(..., random_state=42)` calls (`2232 / 279 / 279`).
  - Early stopping (patience 5) selecting best checkpoint by `sacrebleu` (`~15.24` test BLEU, `~48.48` test chrF).
5. `t2g/train_byt5.py`: Alternative `google/byt5-base` baseline (`"tradueix català a LSC: "` prefix, uppercase targets, `max_length=512`, 8 beams, out-of-range ID clipping).
6. `t2g/check_predictions.py`: Reloads best checkpoint on the exact test split to inspect decoded glosses alongside references.
