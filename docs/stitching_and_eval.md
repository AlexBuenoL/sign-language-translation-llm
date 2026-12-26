# Stage 4: 3D Pose Stitching & Quality Evaluation [TODO]
> Code paths are relative to `src/lsc_slt/`. Run `python -m lsc_slt...` commands from the repo root with
> `export PYTHONPATH=src` (the `slurm/` wrappers set it) or after `pip install -e .`.

## Goal
Build a deterministic + kinematic pose-stitching pipeline that converts a sequence of clean LSC glosses into a continuous, natural 3D skeletal coordinate sequence `(T, J, 3)`, and validate its quality on the LSC-UPF validation split.

## Clip Lookup & Vocabulary Indexing
1. **3D Clip Inventory:** Parse `.eaf` tiers (`Glossa mà activa`, `Glossa mà passiva`) alongside the extracted 3D pose files for each `.mp4` video. Map each raw annotation's `[start_ms, end_ms]` slice to its clean lemma via `data/raw_to_clean_map.json`.
   - Prefer clips segmented from continuous signing over isolated dictionary recordings to preserve natural signing speed and co-articulation.
   - If multiple 3D instances exist per clean gloss, index all instances (and select either by lowest boundary Euclidean distance to adjacent clips or by median duration). A clean gloss can be mapped to multiple raw glosses: `"ACOMPANYAR": ["1ACOMPANYAR3-6", "3ACOMPANYAR1"]`, and a raw gloss can be shared by multiple video slices. 
2. **OOV Handling during Inference:**
   - First apply lemmatization/formatting lookup.
   - For synthetic corpus generation, filter out sentences where `< 85–90%` of predicted glosses exist in the 3D inventory. For remaining minor OOVs, optionally substitute the nearest in-vocabulary gloss via cosine similarity of Catalan word embeddings.

### Clip Extraction: `poses/extract_clips.py` -> `data/raw_gloss_to_clips.json`
Run directly (no `.sh`): `python -m lsc_slt.poses.extract_clips [--workers N] [--overwrite] [--keep_unmapped] [--dry_run] [--data_dir ... --base_dir ...]`.
- **Input:** `.eaf` + `.mp4`/`.mov` in `/home/usuaris.new/alex.bueno/stitching/data/lsc_upf_data`; `data/raw_to_clean_map.json`; `data/t2g_dataset.jsonl` (for splits).
- **Video resolution:** the `/Volumes/LaCie/...` `MEDIA_URL` prefix is ignored; the video is looked up next to the `.eaf` by the `RELATIVE_MEDIA_URL`/`MEDIA_URL` basename stem (fallback: `.eaf` stem), `.mp4`/`.mov`, case-insensitive.
- **Annotations:** `ALIGNABLE_ANNOTATION`s of `Glossa mà activa` and `Glossa mà passiva` (ms from `TIME_ORDER`). A passive annotation with the same raw gloss and overlapping time as an active one (symmetric two-handed sign) is dropped, keeping the active one. `end_ms <= start_ms` is skipped.
- **Unmapped glosses:** raw glosses absent from `raw_to_clean_map.json` are logged, counted in `data/unmapped_clip_glosses.json`, and skipped (use `--keep_unmapped` to extract them anyway).
- **Output clips:** `data/lsc_upf_vocab/<sanitize_dirname(raw_gloss)>/<eaf_stem>__<annotation_id>__<start>_<end>.mp4`. `sanitize_dirname` keeps Unicode letters/digits and `-_.`, percent-encodes every other byte (`"` -> `%22`, `/` -> `%2F`, `:` -> `%3A`, space -> `%20`), is injective, and hash-truncates names over 180 bytes; collisions are asserted against.
- **Slicing:** frame-accurate re-encode (`-ss` before `-i`, `-t`, `libx264 -preset fast -crf 18`, `-an`, yuv420p), never `-c copy`; parallel via `ProcessPoolExecutor` (1 ffmpeg thread per worker). Existing non-empty clips are skipped, so re-runs resume.
- **Manifest (`data/raw_gloss_to_clips.json`):** key = exact unmodified raw gloss; value = list of `{clip_path (relative to the stitching root), source_eaf, source_video, annotation_id, tier, start_ms, end_ms, duration_ms, split}`. Clips that failed to extract are omitted.
- **Split invariant:** `split` (`train`/`val`/`test`) reproduces the 80/10/10 `train_test_split(random_state=42)` of `t2g/train_m2m.py` over the lines of `t2g_dataset.jsonl`, and a clip inherits the split of the `Traducció` sentence containing its temporal midpoint (same rule as `t2g/prepare_dataset.py`). Clips outside any sentence get `"unassigned"`. Only `train` clips should feed synthetic generation when evaluating on val/test.

### 3D Pose Extraction: `poses/extract_poses.py` -> `data/lsc_upf_poses_3d/`
Run: `sbatch slurm/poses/extract_poses.sh` (conda `env-pose` (separate from `env-slt`: mediapipe 0.10.14 needs numpy<2), CPU only, resumable; log `logs/extract_3d_<jobid>.out`). Local/cluster check: `python -m lsc_slt.poses.extract_poses --dry_run` (verifies inputs, split sizes, writes `data/pose_extraction_dry_run.json`, runs a NaN-free `assemble()` self-test; no MediaPipe). Other flags: `--max_items N` (per set; manifests then get a `.max<N>` suffix so a smoke test cannot overwrite the full ones), `--only {vocab,train,val,test,all}` (default `all`; `sbatch slurm/poses/extract_poses.sh --only train` forwards args), `--workers`, `--min_visibility`, `--overwrite`. Needs a mediapipe version that still ships `mp.solutions.holistic` (e.g. `0.10.14`).
- **Extractor:** `mp.solutions.holistic.Holistic(static_image_mode=False, model_complexity=2)`, state reset between clips.
- **Layout `(T, 76, 3)` float32:** `[0:11]` pose (nose, L/R ear, L/R shoulder, elbow, wrist, hip), `[11:32]` left hand, `[32:53]` right hand, `[53:76]` face (7 outer lip, 4 inner lip, 6 eyebrow, 6 eye mesh points). Full index table: `data/lsc_upf_poses_3d/keypoint_layout.json`.
- **Coordinates:** MediaPipe-normalized with x and z multiplied by W/H (isotropic, image-height units). Each hand is translated so its landmark 0 equals the same-side body wrist (hand `z` is wrist-relative in MediaPipe, so this puts it in the arm's depth frame). Canonical hip-centering/shoulder alignment is *not* applied here (stitching stage 1).
- **Missing data:** undetected frames and low-visibility pose points (`< --min_visibility`, default 0.3) are linearly interpolated per keypoint (edges held); hand never detected -> collapsed on the body wrist; face never detected -> nose position; pose never detected -> item fails. Arrays are asserted NaN/inf-free.
- **Vocab output:** `data/lsc_upf_poses_3d/vocab/<sanitized_gloss>/<clip_stem>.npy`; manifest `data/raw_gloss_to_poses.json` = `raw_gloss_to_clips.json` entries plus `pose_path`, `num_frames`, `fps`, `valid_frac` (per-group detection fraction; useful to filter poor clips).
- **Validation GT:** the 279 val sentences of `t2g_dataset.jsonl` (same deterministic 80/10/10 split, `random_state=42`), sliced from `data/lsc_upf_data/` by `metadata.file/start_ms/end_ms` (frame = round(ms*fps/1000)) -> `data/lsc_upf_poses_3d/val_gt/<eaf_stem>__<start>_<end>.npy`; manifest `data/val_gt_poses.json` (list of `{sentence_idx, file, start_ms, end_ms, ca, lsc, source_video, split, pose_path, num_frames, fps, valid_frac}`).
- **Train / test GT:** same procedure and schema for the `train` and 279 `test` sentences (2,228 of the 2,232 `train` sentences; 4 have no `.eaf`/video) -> `data/lsc_upf_poses_3d/{train,test}_gt/<eaf_stem>__<start>_<end>.npy`, manifests `data/train_gt_poses.json` / `data/test_gt_poses.json` (`split` = `train` / `test`). Coordinates are raw extractor units (not canonical), like `val_gt`; apply `stitching.canonical.canonicalize` at load time to compare with stitched data. Existing `.npy` files are skipped, so adding splits to a finished run only extracts the new ones.
- Failures are listed in `data/pose_extraction_failures.json` and omitted from the manifests.
- **Result:** 26,877 clips / 4,223 raw glosses, 25 fps everywhere. 21,443 clips are `train`. Clips are short: median 10 frames, IX1 median 3, and 5% have ≤ 2 frames.

### Stitching & Validation Ablation: `stitching/evaluate.py` -> `logs/stitching_eval_report.json`
**Run:** `sbatch slurm/stitching/evaluate.sh [--max_samples N] [--sources {oracle,t2g,both}]`
- Uses conda `env-slt` and 1 GPU for T2G.
- Needs `scipy`, plus `matplotlib` for the GIFs (without it the visuals are skipped).
- Log: `logs/stitch_eval_<jobid>.out`.

**Check:** `python -m lsc_slt.stitching.evaluate --dry_run [--base_dir . --max_samples 5]`
- No T2G model is loaded; the `t2g` source is simulated as the oracle glosses plus one injected OOV token.
- Missing `.npy` files are replaced by synthetic skeletons, so the check also works locally.
- Runs numerical self-tests and writes `logs/stitching_eval_report.dry_run.json` plus one `dry_run_*.gif`.

**Other flags:** `--t2g_ckpt`, `--n_visuals`, `--alpha_crop`, `--bridge {cubic,linear}`, `--min_bridge`, `--max_bridge`, `--cutoff_hz`, `--num_beams`, `--batch_size`.

- **API** (`stitching/pipeline.py`; Stage 5 imports it):
  - `stitch_catalan_sentence(ca_text, mode="interp_butterworth", ctx=None, rng=None)` returns a dict with:
    - `poses`: `(T, 76, 3)` float32, canonical
    - `frame_labels`: clip index, or `-1` for a transition frame
    - `glosses`, `lemmas`, `oov`, `coverage`, `anchor_signer`
    - `clips`: raw gloss, signer, `pose_path` and trim range of each stitched sign
  - `stitch_glosses(tokens, bank, mode, rng=None, anchor=None)` skips the T2G step.
  - `ctx` is a cached `StitchContext(base_dir, t2g_ckpt, cfg)` holding the T2G model and the `ClipBank`.
- **T2G:**
  - The checkpoint is `best_model_checkpoint` from `models/m2m_t2g/checkpoint-*/trainer_state.json`; `--t2g_ckpt` overrides it.
  - Decoding: `M2M100Tokenizer` with `src_lang="ca"`, `forced_bos_token_id = __lsc__` (asserted to exist, which rejects a ByT5 checkpoint), 5 beams, `max_new_tokens=128`. The output is uppercased and consecutive duplicates are collapsed.
  - Val BLEU/chrF of the predictions go to the report. The best val BLEU in the training log is 15.83.
- **Clip selection** (signer-anchored, `split=="train"` only, asserted on every pick):
  0. **Token to lemma:** exact key of `clean_to_raw_map.json`, else `standardize_gloss()`. Otherwise the token is OOV (`unknown_lemma`); a lemma without a train clip is OOV (`no_train_clip`). OOV tokens are skipped. Coverage = in-vocabulary tokens / tokens.
  1. **Anchor signer:** the signer (5th `_` field of the eaf name, 11 signers) whose train clips cover the most lemmas of the sentence.
     - Real sentences have a single signer.
     - On average one signer covers 97.8% of a val sentence's in-vocabulary glosses.
     - The stitched sentence therefore keeps one body, one handedness, one face and one signer's personal variants.
  2. **Variant preference** (`dispreferred_variants`). T2G lemmas carry no location or spelling information, so when a lemma has a neutral alternative, two kinds of variant are avoided:
     - **Fingerspelled** (`dc: …`, `A-N-N-A`) when a signed form exists. This affects 9 lemmas, e.g. `MAR`, `COM`, `FER`.
     - **Location-marked** when a neutral form exists. A location-marked variant has a body-location token (`BODY_LOCATIONS`: `MÀ`, `BRAÇ`, `CAP`, `OÏDA`, `PEU`, `NAS`, …) that is not part of the lemma itself. Examples: `IX-oïda-1` → `IX`, `INFLAR-5d-peu` → `INFLAR`, `PICOR-E-mà` → `PICOR-E`.
     - Lemmas whose only forms are marked keep all of them. `O` ("or") and `I` ("and") are fingerspelled throughout LSC-UPF (`dc: O`: 117 clips), and every `MAL-DE` variant names a body part.
     - Effect on the 279 val sentences: 94 lemmas avoid some variants, 4.2% of picks change variant, coverage is unchanged, and clips from the anchor signer go from 96.2% to 95.7%.
  3. **Pool:** the lemma's train clips, taking the first non-empty set in this order: good ∧ anchor, then good, then anchor, then any.
     - A "good" clip is a preferred variant, active tier, has ≥ 2 frames, is within [0.5, 2]× the lemma's median length, and has right-hand `valid_frac` ≥ 0.5.
     - Because the preference is part of "good", a neutral form from another signer beats the anchor's location-marked one. Meaning takes priority over signer consistency.
  4. **Raw variant:** the pool's most frequent preferred raw gloss, i.e. the anchor signer's usual neutral form.
     - Example: BF, DC and GW use `DOLOR-1d`, the other signers `DOLOR-8`.
     - It equals the global most-frequent variant for 90% of clips.
     - A flat pool over all variants would over-pick rare variants just because they happen to be spatially close.
  5. **Clip:**
     - First gloss: the length closest to the variant's median.
     - Later glosses: the smallest mean L/R wrist distance, in canonical coordinates, from the previous clip's last kept frame to the candidate's first kept frame.
  - **Stochastic mode** (`rng`, for synthetic data):
    - Variant: sampled in proportion to clip count (the corpus distribution).
    - Clip: uniform among the 3 nearest.
    - Anchor: uniform among tied signers only. Pass `anchor=` to spread synthetic sentences over signers.
- **Canonical normalization:**
  - Each clip and each GT sentence has its own median hip midpoint subtracted and is divided by its own median 3D shoulder width (units = shoulder widths).
  - The offset is one per clip, not per frame, so MediaPipe's estimated (often off-screen) hips do not inject jitter into the joints.
  - No rotation is applied, because MediaPipe z is noisy and the camera is frontal.
- **Modes** (the same clips are used in every mode):
  - `raw`: concatenation.
  - `interp`:
    - **Trim:** Walsh's rest-frame crop on the most-travelled wrist (`alpha_crop=0.05`). Skipped if T < 6 or if fewer than max(3, ⌈T/2⌉) frames would remain.
    - **Bridge length:** K = clip(round(wrist gap / mean exit–entry wrist speed), 2, 8) frames between clips.
    - **Bridge shape:** cubic Hermite with per-joint exit/entry velocities as tangents (velocity-continuous joins), or linear.
  - `interp_butterworth`: `interp` + `butter(4, 8 Hz, fs=25, output="sos")` + `sosfiltfilt` along time, with the padding shortened for short sequences.
- **Metrics:**
  - Scope: 53 joints = pose + hands (face excluded), canonical units. Gloss source `oracle` = GT val glosses, `t2g` = predictions.
  - **Boundary jerk ratio:**
    - Jerk = ‖Δ³p‖·fps³ averaged over joints, per 4-frame window.
    - Boundary windows touch a transition frame or span two clips; interior windows lie inside one clip.
    - Ratio = mean boundary jerk / mean interior jerk, pooled over sentences; the per-sentence median is also reported.
    - Since the filter also denoises clip interiors (which raises the ratio), compare `boundary_jerk_vs_raw` across modes. Read `interior_jerk_vs_raw` as articulation damping.
    - `real_gt_reference` is the same ratio on the real val sequences at their annotated gloss boundaries (gaps between active-tier annotations; lead-in/out ignored). Use it as the target value rather than assuming 1.0.
  - **DTW-MJE:** DTW over frames with a mean-joint-Euclidean cost against the canonical `val_gt` sequence, normalized by path length. For ablation only (see the caveat below).
  - **Coverage:** token-level, sentence mean, number of sentences ≥ 0.85 / ≥ 0.90, and the top OOV glosses.
  - **Duration ratio** `T_stitched / T_real`: real inter-gloss gaps are a median of 2.6 frames (p90 4.2) and lead-in/out is about 0, so `interp` should land near 1.
- **Outputs:**
  - The report (`config`, `t2g`, `oracle_coverage_all_val`, `real_gt_reference`, `results[source][mode]`, `results[source].coverage`, `results[source].selection` (anchor histogram, pool levels), `per_sentence`).
  - `logs/stitch_visuals/val_<sentence_idx>.gif` + `.png`: 10 fully covered sentences, panels real GT | oracle raw | oracle interp_butterworth, front x–y view, transition frames flagged in red.
- **Check values:**
  - Asserted on every run: the split check (val rows ⊆ the 80/10/10 val split with identical file/text/glosses) and fps == 25.
  - The oracle token coverage on all 279 val sentences must be **0.926** (172 sentences fully covered).

### Stitched Train Set: `stitching/generate_train.py` -> `data/lsc_upf_poses_3d/train_stitched/`
**Run:** `sbatch slurm/stitching/generate_train.sh [--max_items N] [--min_coverage X] [--no-own_clip_fallback] [--overwrite]` (CPU only, `env-slt`, log `logs/stitch_train_<jobid>.out`). **Check:** `python -m lsc_slt.stitching.generate_train --dry_run --base_dir . [--max_items 5]` (synthetic skeletons, writes nothing).
- Stitches the 2,232 `train` sentences from their ground-truth `lsc` glosses (no T2G) with `interp_butterworth`, reusing `ClipBank`, `select_clips` and `render` (`stitching/clip_bank.py`, `selection.py`, `render.py`). Deterministic.
- **Anti-leakage:** for sentence `i`, a `BankView` removes every train clip with `source_eaf == file_i` and a time span overlapping `[start_ms_i, end_ms_i]`. In strict mode a lemma left without clips becomes OOV `no_train_clip`; by default it falls back to its own clips (next bullet). Every pick is re-asserted: `split == "train"`, and an own clip only if the lemma has no other. Overlap is used instead of exact equality because a gloss span never equals its sentence span.
- **Own-clip fallback** (`--own_clip_fallback`, default on; `--no-own_clip_fallback` = strict): a lemma with no train clip outside sentence `i` keeps its own clips. 47.6% of train lemmas (1,069 / 2,247) have a single clip; strict exclusion drops train token coverage to 94.2% and removes 1,153 lemmas from the stitched set entirely. Val/test are unaffected either way. Report the fallback rate with results of this side experiment.
- **Output:** `<eaf_stem>__<start>_<end>.npy`, the same names as `train_gt/`; `(T, 76, 3)` float32 in **canonical** coordinates (shoulder widths), unlike the raw `train_gt`. Manifest `data/train_stitched_poses.json`: `sentence_idx, file, start_ms, end_ms, ca, lsc, split, source, mode, canonical, pose_path, num_frames, fps, coverage, oov, lemmas, anchor_signer, n_excluded_clips, n_fallback_clips, fallback_lemmas`. Skipped sentences (no usable clip / below `--min_coverage`) go to `data/train_stitched_failures.json`.

## 5-Stage Kinematic Stitching & Smoothing Pipeline
How the `stitching/` package maps onto the stages below:
- Stages 1–4 are implemented. Stage 1 has no rotation; stage 3 uses the simplified K = gap / speed rule with a cubic bridge.
- Stage 5 is intentionally skipped: continuous-signing slices are already at natural speed, and the duration ratio is reported instead.
Implement modularly so each stage can be ablated on the validation split:
1. **Canonical Skeleton Normalization:** Translate every frame so the hip midpoint sits at `(0, 0, 0)` and rotate so shoulders align along a fixed reference plane, eliminating inter-signer bone length and camera variance.
2. **Velocity-Based Boundary Cropping:** Track cumulative 3D Euclidean displacement of the dominant wrist from the start and end of each clip; trim static rest-pose lead-in/lead-out frames below movement threshold `alpha_crop`.
3. **Velocity-Bounded Transition Interpolation (`U_stitch`):** Given 3D distance `Delta` between the last frame of sign `i` and first frame of sign `i+1`, solve for transition frame count `U_stitch` such that hand speed `(fps * Delta) / U_stitch` stays bounded between sign `i` exit velocity and sign `i+1` entry velocity (minimizing velocity std dev if multiple integers satisfy the bound), then linearly interpolate bridge frames.
4. **Frequency-Domain Low-Pass Filtering:** Apply a 4th-order zero-phase Butterworth filter (`scipy.signal.butter` + `sosfiltfilt`) along the temporal axis per joint coordinate. Tune cutoff `c` strictly below Nyquist (`0.5 * fps`, e.g., `6–12 Hz` for 25–30 fps video) to remove boundary kinks without damping crisp finger articulation.
5. **Duration / Frame-Rate Alignment:** Resample stitched sequences if needed so frame-length distribution matches the real LSC-UPF training set mean.

## Quality Evaluation Protocol (on LSC-UPF Validation Split)
Using the 279 validation sentences (comparing stitched ground-truth glosses against real continuous 3D sequences). `stitching/evaluate.py` implements items 1, 3 and 4 (10 GIFs), plus coverage and duration ratio. Spectral fidelity (item 2, the Butterworth cutoff sweep) is not implemented yet.
1. **Intrinsic Kinematic Smoothness (Reference-Free):** Compute 3rd-order finite-difference Mean Per-Joint Jerk (`MPJJ`) inside transition windows vs. inside unedited sign clips. Target a boundary-to-interior ratio `R_jerk ≈ 1.0` without degrading intra-sign `MPJJ`.
2. **Spectral Fidelity:** Compute Power Spectral Density (`rfft`) cosine similarity and frequency overlap in `[1 Hz, 0.5 * fps]` between real and stitched validation sequences to select the Butterworth cutoff `c`.
3. **Geometric Trajectory Alignment (`DTW-MJE`):** Compute Dynamic Time Warping Mean Joint Error on canonicalized 3D poses. **Caveat:** Use DTW-MJE *only* for intra-pipeline ablations (e.g., raw concat vs. interpolation vs. Butterworth), never against neural pose regressors (which artificially lower DTW-MJE via under-articulated mean poses).
4. **Qualitative Visual Audit:** Export 20–30 stitched validation sequences as 3D skeleton videos/GIFs side-by-side with real validation skeletons to verify absence of hand teleportation or limb snapping.