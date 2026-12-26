# Stage 6: MedDialog Translation & Synthetic Dataset Pipeline [TODO]
> Code paths are relative to `src/lsc_slt/`. Run `python -m lsc_slt...` commands from the repo root with
> `export PYTHONPATH=src` (the `slurm/` wrappers set it) or after `pip install -e .`.

## Goal
Translate English medical dialogue sentences (**`OpenMed/MedDialog`**, referred to as "meddialog" in our scripts, files and ids) into Catalan using `BSC-LT/salamandraTA-7b-instruct` (v3), predict LSC glosses with the trained M2M100 T2G model, and stitch 3D pose sequences to create a large-scale synthetic Sign2Text training corpus.

## Dataset schema (`OpenMed/MedDialog`)
| Split | Rows | Use |
|---|---|---|
| `train` | 226,557 | Only split used (sentence source) |
| `validation` | 25,174 | Kept untouched, never read |

Fields: `patient_message`, `doctor_response`, `dialogue_context`. We use `patient_message` and `doctor_response`.

## Step 0: English Sentence Preparation (`synthetic/prepare_sentences.py`, CPU)
Run on a CPU compute node (e.g. via `srun`; no SLURM wrapper). Needs `datasets` and `nltk` (+ `punkt_tab`) in `env-slt`; both are imported lazily, so `--dry_run` works locally with the stdlib only.
```bash
cd /home/usuaris.new/alex.bueno/stitching && export PYTHONPATH=src
python -m lsc_slt.synthetic.prepare_sentences --dry_run          # synthetic rows, asserts, writes nothing
python -m lsc_slt.synthetic.prepare_sentences --max_rows 1000    # smoke test
python -m lsc_slt.synthetic.prepare_sentences                    # full train split
```
1. Load `OpenMed/MedDialog` (`split="train"`), optionally limited with `--max_rows N`.
2. Extract `patient_message` (`speaker="patient"`) and `doctor_response` (`speaker="doctor"`); `row_idx` is the row index in the train split.
3. Clean web-consultation boilerplate (e.g. "Thanks for your question on Health Care Magic.", "Hello Doctor,", sign-offs), URLs/emails, bullets and whitespace; fix missing spaces after sentence-final punctuation (`ache.Please` -> `ache. Please`); split into sentences with `nltk.tokenize.sent_tokenize`.
4. Keep sentences of **4–30 words** (`--min_words/--max_words`; matches LSC-UPF utterance lengths) and deduplicate on the normalized text (lowercase, collapsed whitespace, no punctuation), keeping the first occurrence's metadata.
5. Output `data/meddialog_en_sentences.jsonl` (`/home/usuaris.new/alex.bueno/stitching/data/` on the cluster), one object per line:
   ```json
   {"id": "meddialog_0000001", "row_idx": 0, "speaker": "patient", "en": "..."}
   ```
   Ids are sequential (1-based, 7 digits) after deduplication. The script prints the total, word-length percentiles (p50/p90/p95), drop counts and 10 random samples.

## Step 1: English → Catalan Translation (`BSC-LT/salamandraTA-7b-instruct`, v3)
- **Execution:** Run batched offline inference via `vLLM` (or `transformers` FP16/BF16 batched generation) on the SLURM GPU partition.
- **Official ChatML translation template** (render with `tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)`):
  ```python
  messages = [
      {"role": "system", "content": ""},  # empty content is required by the model card
      {"role": "user", "content": f"Translate the following text from English into Catalan.\nEnglish: {sentence} \nCatalan: "},
  ]
  ```
  Note the **trailing space after `{sentence}`** and **after `Catalan:`**; do not strip them.
- **Script:** `synthetic/translate.py` (+ `slurm/synthetic/translate.sh`, SLURM `-p mt --gres=gpu:2`, 40G RAM, `env-vllm`, `PYTHONNOUSERSITE=1`). Greedy decoding (`SamplingParams(temperature=0.0, max_tokens=256)`), `vllm.LLM(tensor_parallel_size=2, gpu_memory_utilization=0.90, dtype=auto, max_model_len=1024)`. The ~15.5 GB bf16 weights leave no KV-cache room on one 16 GB GPU, hence tensor parallel 2 (`--dtype float16` on V100/T4, `bfloat16` on Ampere/Ada).
- **Sharding & resume:** row `i` of `data/meddialog_en_sentences.jsonl` goes to shard `i % --num_shards`; output `data/meddialog_ca_shard_{shard_id}_of_{num_shards}.jsonl` with `{"id", "row_idx", "speaker", "en", "ca"}` (whitespace/newlines in `ca` collapsed; empty translations kept as `"ca": ""` and filtered downstream). Output is appended and `fsync`'d every `--chunk_size 2048` rows; rerunning the same command skips finished ids and repairs a truncated last line, so timeouts/preemption lose at most one chunk. In a SLURM array job `--shard_id` defaults to `$SLURM_ARRAY_TASK_ID`.
```bash
cd /home/usuaris.new/alex.bueno/stitching && export PYTHONPATH=src
python -m lsc_slt.synthetic.translate --dry_run                 # prints 5 prompts, no model (works locally)
sbatch slurm/synthetic/translate.sh --max_samples 2000        # benchmark: read sent/s from logs/translate_meddialog_*.out
sbatch --array=0-3 slurm/synthetic/translate.sh --num_shards 4  # full run, 4 parallel 2-GPU jobs
```
  Throughput is unmeasured: benchmark 2,000 sentences first, and consider subsampling (the T2G + 3D coverage gate will discard many sentences anyway).
- **Pre-filtering English inputs**: Step 0 already keeps conversational doctor–patient turns of 4–30 words, matching the clinical dialogue register of LSC-UPF (`OTO`, `DER`, `GIN` recordings) and removing boilerplate, URLs and overly long paragraphs.

## Steps 2–3: Filtering, T2G, Stitching & Serialization (`synthetic/generate.py`, 1 GPU)
**Run:** `sbatch slurm/synthetic/generate.sh [--max_kept 50000]` (SLURM `-p mt --gres=gpu:1`, 40G RAM, 12 h, `env-slt`, `PYTHONNOUSERSITE=1`; log `logs/meddialog_slt_<jobid>.out`). **Check:** `python -m lsc_slt.synthetic.generate --dry_run --base_dir .` (works locally).
```bash
cd /home/usuaris.new/alex.bueno/stitching
sbatch slurm/synthetic/generate.sh --max_kept 2000     # smoke test: T2G sent/s + funnel in the log
sbatch slurm/synthetic/generate.sh --max_kept 50000    # first iteration -> data/meddialog_stitched_50k.json
sbatch slurm/synthetic/generate.sh                     # everything -> data/meddialog_stitched.json
```
**Env:** `env-slt` (Python 3.12, torch 2.11.0+cu128, transformers 5.19.0). The node driver supports CUDA up to 12.8, so a CUDA 13 torch cannot use the GPU; the SLURM script stops if no GPU is visible.

1. **Inputs + text filter:**
   - The script reads `data/meddialog_ca_shard_{0,1}_of_2.jsonl` (`--inputs`). A missing shard is an error; a truncated last line is skipped with a warning.
   - It sorts rows by numeric id, which restores the synthetic/prepare_sentences.py order whatever the shard count.
   - Rows are dropped, in this order and each counted in the funnel:
     - repeated id;
     - empty `ca`;
     - untranslated rows (`ca.lower() == en.lower()`);
     - `ca` outside `--min_words 3` .. `--max_words 35` (whitespace words);
     - a duplicate of the normalized `ca`: NFC, lowercase, punctuation → space (Unicode-aware, so accents survive), collapsed whitespace. The first id wins.
2. **Order:** `--order shuffle` (default) applies a `--seed 42` permutation after dedup.
   - With `--max_kept N` the kept rows are spread over all dialogues.
   - A larger N processes a superset of the same rows: a `--max_kept 2` run is asserted to be a prefix of the unlimited one.
   - `--order id` keeps the id order.
3. **T2G:** `t2g.inference.T2G` on the best checkpoint of `models/m2m_t2g` (`resolve_t2g_checkpoint`, `--t2g_ckpt`).
   - Settings: `src_lang="ca"`, forced BOS `__lsc__`, `--num_beams 4`, `--batch_size 64`, `--max_new_tokens 96`; length-sorted batches.
   - `--dtype auto` loads fp32, decodes 32 sentences, casts to bf16 (Ampere+) or fp16 (V100/T4; fp32 on CPU), decodes them again and logs how many outputs are identical.
   - Rows are processed in chunks of `--chunk_size 4096`. Uncached rows are decoded and appended to `data/meddialog_t2g_cache.jsonl` with an fsync.
     - Cache record: `{id, ca, t2g (raw lowercase output), n_glosses, n_lemmas, coverage}`.
   - Resume: a rerun decodes only ids that are missing or whose `ca` changed, and a truncated last line is repaired. At most one chunk past the `--max_kept` stop point is decoded, and it stays cached.
   - `meddialog_t2g_cache.meta.json` records the checkpoint, beams and `max_new_tokens`. A run with other settings exits; pass a new `--t2g_cache`.
4. **Coverage gate** (recomputed from the cached output against the current clip bank):
   - Tokens are `to_gloss_tokens` (uppercased, consecutive duplicates collapsed). `resolve_tokens` checks them against `clean_to_raw_map.json` + `standardize_gloss` + at least one `split == "train"` clip in `raw_gloss_to_poses.json`.
   - A row is dropped if:
     - the T2G output is empty;
     - coverage = in-vocabulary tokens / tokens `< --min_coverage 0.85`;
     - it has fewer than `--min_glosses 3` stitched lemmas.
5. **Stitching:**
   - The pipeline is `select_clips` + `render(..., "interp_butterworth")` from `stitching/selection.py` and `stitching/render.py`, with the validated defaults of `StitchConfig`.
   - Every row gets its own `rng = default_rng([seed, id_number])`, so the result does not depend on the processing order. It drives:
     - the raw variant, sampled in proportion to clip count;
     - the clip, uniform among the 3 nearest;
     - the anchor signer.
   - **Anchor:** drawn uniformly among the signers whose train clips cover ≥ `--anchor_slack 0.9` × the best signer's number of the sentence's lemmas. Train clips are skewed (FB 5,498 … FW 739), and the existing best-signer rule (`--anchor_slack 1.0`) would concentrate on FB/TT.
   - Rows are then dropped if the coverage / lemma gate fails after degenerate clips became OOV, or if `T` is outside `--min_frames 15` .. `--max_frames 512`.
   - Checks on every kept row:
     - the output is `(T, 76, 3)`, `float32` and NaN-free;
     - every picked `pose_path` is one of the train-split clips in `raw_gloss_to_poses.json`, as an independent leak check.
6. **Storage:**
   - Arrays go to `data/lsc_upf_poses_3d/meddialog_stitched/shard_<id_number // 10000:03d>/<id>.npy`, in canonical coordinates (shoulder widths).
     - At most 10,000 files per folder.
     - Paths are stable across filter settings and runs.
     - An identical existing file is not rewritten, unless `--overwrite`.
   - The manifest is `data/meddialog_stitched_50k.json` for `--max_kept 50000` (`--manifest` to override). It is a JSON list with one object per line, so `s2t.data.load_manifest(expected_split="train")` / `PoseTextDataset` can load it.
     ```json
     {"id": "meddialog_0001234", "sentence_idx": -1234, "row_idx": 154, "speaker": "doctor", "en": "...", "ca": "...",
      "lsc": "<T2G glosses, uppercase>", "split": "train", "source": "meddialog_t2g_stitched", "mode": "interp_butterworth",
      "canonical": true, "pose_path": "data/lsc_upf_poses_3d/meddialog_stitched/shard_000/meddialog_0001234.npy",
      "num_frames": 142, "fps": 25.0, "coverage": 0.9231, "oov": [["X", "unknown_lemma"]], "lemmas": ["..."], "anchor_signer": "TT"}
     ```
     - `sentence_idx = -id_number` is unique and never overlaps the real LSC-UPF indices (`check_disjoint`).
     - The GT-only fields of `train_gt_poses.json` (`file`, `start_ms`, `end_ms`, `source_video`, `valid_frac`) do not apply and are left out.
7. **Funnel** (printed, and saved as `<manifest stem>.funnel.json`):
   - input → each text drop → text-filtered → T2G-processed (with the stop reason) → each gate drop → kept;
   - mean coverage and mean / p50 / p95 frames of the kept rows;
   - anchor-signer histogram, pool levels, fraction of clips from the anchor;
   - top OOV tokens;
   - T2G sentences/s and cache hits.
