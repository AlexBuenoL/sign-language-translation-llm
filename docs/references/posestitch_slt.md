# POSESTITCH-SLT: Implementation Reference
- **Citation & Code:** Joshi, A., Sharma, V., Singh, S., & Modi, A. (2025). *POSESTITCH-SLT: Linguistically Inspired Pose-Stitching for End-to-End Sign Language Translation*. arXiv:2511.00270v1. Code: `https://github.com/Exploration-Lab/PoseStich-SLT`.
- **Core Relevance to LSC Stitching:**
  - Demonstrates that large-scale synthetic pose sequences stitched from discrete sign clips improve gloss-free Sign-to-Text translation (`+2.59` BLEU-4 on How2Sign; `+2.88` BLEU-4 on iSign) using a standard Transformer encoder-decoder without visual CNN/GNN backbones.
  - Establishes concrete dataset engineering rules: `>90%` lexical coverage filtering on parallel corpora, short-sentence merging to match target utterance lengths, mean-duration frame subsampling ($x = \bar{T}_{\text{gen}} / \bar{T}_{\text{real}}$), and stochastic stride augmentation ($s \in \{1, 2, 3\}$).
  - Introduces a single-stage linear annealing sampling schedule ($p_{\text{real}}: 0.0 \rightarrow 0.85$ over $60\text{k}$ steps) that outperforms disjoint pretrain-then-finetune curricula.

---

## 1. Input Representation & Skeleton Normalization
- **Extractor & Raw Topology:** MediaPipe Holistic extracting 2D coordinates $(x, y)$ from 576 raw landmarks (21 left hand, 21 right hand, 33 body pose, 468 face mesh).
- **Selected Keypoint Subset ($J = 76$, flattened vector $x_t \in \mathbb{R}^{152}$):**
  - **Hands ($42$ keypoints):** All `21` left-hand + all `21` right-hand landmarks.
  - **Upper Body ($11$ of $33$ keypoints):** Drops 22 lower-body/redundant indices `[1, 3, 4, 6, 9, 10, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]` (knees, ankles, heels, foot indices, inner/outer eyes, pose mouth, pose hand tips, hips). Retains 11 upper-body/head landmarks: `[0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16]` (nose, eye centers, ears, shoulders, elbows, wrists).
  - **Face ($23$ of $468$ keypoints):** Exact FaceMesh indices:
    - Mouth/Lips (`4`): `[61, 291, 17, 0]` (`MouthRight`, `MouthLeft`, `LipsLowerOuter`, `LipsUpperOuter`).
    - Eyebrows (`6`): `[70, 105, 107]` (`RightEyebrowUpper`), `[300, 334, 336]` (`LeftEyebrowUpper`).
    - Eyes (`12`): `[161, 158]` (`RightEyeUpper`), `[33, 163, 153, 133]` (`RightEyeLower`), `[388, 385]` (`LeftEyeUpper`), `[263, 390, 380, 362]` (`LeftEyeLower`).
    - Nose (`1`): `[9]` (`Nosetop`).
- **Confidence Threshold & Missing-Keypoint Interpolation:**
  - Confidence cutoff: $\tau_{\text{conf}} = 0.8$.
  - For any keypoint $j$ at frame $t$ with confidence $c_{t,j} < 0.8$, replace $(x_{t,j}, y_{t,j})$ with the coordinates from the nearest temporal frame $t' = \arg\min_{k \neq t} |k - t|$ (searching left and right) satisfying $c_{k,j} \ge 0.8$.
- **Spatial/Canonical Normalization & Truncation:**
  - Sequences are normalized per signer to reduce inter-signer scale/position variance (exact origin-centering and bone-length scaling formulas are omitted in the paper; inspect official repo before replicating).
  - Hard temporal cap: sequences exceeding `max_frames = 300` are truncated after frame 300.

---

## 2. Vocabulary Lookup, Clip Selection & OOV Handling
- **Source Dictionaries:** Isolated word-level sign video datasets—**WLASL** (ASL, `2,000` unique words) and **CISLR** (ISL, `4,764` unique words).
- **Lookup & Word-Order Mapping:**
  - Spoken English sentence tokens are matched directly against isolated sign dictionary word labels.
  - Due to the absence of reliable ASL/ISL syntactic parsers, spoken word order is used directly as the sign sequence order (**Same Word Order, SWO**).
  - Multi-instance disambiguation rules (when a word has multiple signer clips in WLASL/CISLR) are not specified in the text.
- **Vocabulary Overlap Thresholds:**
  - **Template Generation (`BLiMP`):** Strict `100%` vocabulary intersection between BLiMP (`2,816` words across `67` paradigms / `12` phenomena) and isolated dictionaries, yielding `508` overlapping words for WLASL (`BLIMP-ASL`: `2,880,008` sentences, `456` realized unique words) and `504` overlapping words for CISLR (`BLIMP-ISL`: `22,219,407` sentences, `520` realized unique words).
  - **Parallel Corpus Filtering (`BPCC`, `230M` bitext pairs):** After deduplication, retain sentences with **$> 90\%$ word overlap** with the target isolated sign vocabulary (`WLASL` or `CISLR`).
- **OOV & Rare-Word Handling:**
  - No lemmatization or embedding cosine-similarity fallback is used during pose clip lookup.
  - Post-processing normalizes named entities by replacing person names with `<PERSON>` and replaces tokens with training frequency $< 3$ with `<UNKNOWN>` across both synthetic (`BPCC-ISL`, `BPCC-ASL`) and real (`iSign`, `How2Sign`) splits.

---

## 3. Pose Stitching & Temporal Smoothing Algorithm
- **Step 1 — Clip Retrieval & Concatenation:** For token sequence $w_{1:N}$, retrieve corresponding isolated pose clips $P_1, \dots, P_N$ (where $P_i \in \mathbb{R}^{T_i \times 152}$) and concatenate along the temporal axis.
- **Step 2 — Boundary Rest-Pose Cropping (`alpha_crop`, min frames):**
  - *Not specified in paper:* No rest-pose velocity/energy cropping formula, $\alpha_{\text{crop}}$ threshold, or minimum clip frame length is defined; raw extracted clip boundaries are concatenated directly.
- **Step 3 — Transition Smoothing (`U_stitch`) & Filtering:**
  - Applies boundary-aware temporal smoothing (citing Bulas-Cruz et al., 1993) across clip junctions to suppress abrupt trajectory jumps. Exact transition window width $U_{\text{stitch}}$, velocity bounds, and post-stitching frequency-domain filter specifications (e.g., Butterworth order / cutoff Hz) are omitted from the paper.
- **Step 4 — Frame-Rate / Duration Matching & Stochastic Stride Augmentation:**
  - Isolated dictionary signs are articulated substantially slower than continuous signing, inflating raw stitched lengths to `1,000–5,000` frames vs. `~200–300` frames in continuous corpora.
  - **Mean-Duration Subsampling Rate ($x$):** Compute deterministic subsampling step $x$ by aligning the mean frame count of the synthetic corpus ($\bar{T}_{\text{gen}}$) to the target continuous corpus ($\bar{T}_{\text{real}}$):
    $$x = \text{round}\left(\frac{\bar{T}_{\text{gen}}}{\bar{T}_{\text{real}}}\right)$$
    Sample every $x$-th frame (`x = 4` for ISL/`iSign`; `x = 3` for ASL/`How2Sign`).
  - **Stochastic Speed Jitter:** Apply additional random frame sampling with stride $s \sim \mathcal{U}\{1, 2, 3\}$ during training to simulate cross-domain signer speed variance (e.g., news vs. educational signing).

---

## 4. Synthetic Corpus Construction & Training Curriculum
- **Sentence Length Matching & Merging:**
  - Raw `>90%`-matched BPCC sentences skew significantly shorter than target continuous sign utterances.
  - **`BPCC-ISL` (`1,640,469` sentences):** Sample `90%` of filtered sentences with token length $< 8$ and concatenate **3 sentences into 1**; retain remaining `10%` unmerged to match the `iSign` length distribution.
  - **`BPCC-ASL` (`1,173,536` sentences):** Apply analogous multi-sentence merging combinations to match the `How2Sign` length distribution.
- **Domain / Semantic Similarity Analysis:**
  - Computed post-hoc via SBERT (`sentence-transformers/all-MiniLM-L6-v2`) cosine similarity between synthetic/train sentences and target dev/test splits.
  - Partitioning `BPCC-ISL` into highest vs. lowest semantic similarity subsets yields `4.00` vs. `2.88` test BLEU-4 (`4.91` vs. `2.44` on `iSign` train subsets), proving domain-matched synthetic sentences drive higher downstream translation accuracy.
- **Word-Order Strategies & Empirical Trade-offs:**
  - **SWO (Same Word Order):** Poses stitched in spoken English order.
  - **RWO (Random Word Order):** Poses stitched after randomly permuting token order to inject syntactic noise.
  - **Trade-off:** SWO outperforms RWO on both benchmarks (`How2Sign` test BLEU-4: SWO `4.56` BLiMP / `4.44` BPCC vs. RWO `4.53` BLiMP / `4.32` BPCC; `iSign` test BLEU-4: SWO `3.43` BPCC / `3.09` BLiMP vs. RWO `2.51` BPCC / `1.48` BLiMP). Broad-vocabulary `BPCC` beats template-restricted `BLiMP` on high-vocab `iSign` (`3.43` vs. `3.09`), while `BLiMP` edges `BPCC` on `How2Sign` (`4.56` vs. `4.44`).
- **Synthetic-to-Real Linear Annealing Schedule:**
  - Single-stage blended curriculum (prevents catastrophic forgetting caused by disjoint pretrain $\rightarrow$ finetune).
  - At optimization step $t$, real-data sampling probability $p_{\text{real}}(t)$ scales linearly from $0$ to $p_{\max} = 0.85$ at $T_{\text{anneal}} = 60{,}000$ steps, then remains constant:
    $$p_{\text{real}}(t) = \min\left(0.85,\; \frac{0.85}{60{,}000} \cdot t\right), \quad p_{\text{syn}}(t) = 1 - p_{\text{real}}(t)$$
    For each sample, draw $u \sim \mathcal{U}(0, 1)$; select a real instance if $u < p_{\text{real}}(t)$, else a synthetic pose-stitched instance.
- **Reference Model & Training Hyperparameters (Table 9):**
  - **Architecture:** Vanilla BERT encoder + GPT-2 decoder (HuggingFace Transformers), trained from scratch on `152`-D pose vectors.
  - **Dimensions:** `iSign` = `4` enc / `4` dec layers, `d_model = 512`, `8` heads, `dropout = 0.1`, `lr = 3e-4`; `How2Sign` = `2` enc / `2` dec layers, `d_model = 512`, `4` heads, `dropout = 0.3`, `lr = 1e-4`.
  - **Optimization & Decoding:** `AdamW` (`weight_decay = 0.01`), `constant_schedule_with_warmup` (`warmup_ratio = 0.1`), `batch_size = 16`, BPE decoder vocab `15,000`, `max_length_decoder = 128`, beam search `num_beams = 3`.

---

## 5. Evaluation Metrics & Known Pitfalls
- **Evaluation Protocols & Reported Test Deltas:**
  - **Extrinsic SLT Metrics:** Case-insensitive `BLEU-1..4`, `SacreBLEU-1..4`, and `ROUGE-1/2/L` on continuous benchmarks (`How2Sign`, `iSign`) plus unseen synthetic validation sets.
  - **Intrinsic Pose Metrics:** *None reported* (no DTW-MJE, back-translation accuracy, or frequency-domain spectral overlap evaluations are performed).
  - **Benchmark Gains (Test Split):**
    - `How2Sign` (ASL): No-Pretrain `2.62` BLEU-4 / `13.98` ROUGE-L; Prior SOTA (`GloFE`) `1.97` BLEU-4 / `13.27` ROUGE-L; `POSESTITCH-SLT (BLiMP SWO)` **`4.56` BLEU-4** / `16.96` ROUGE-L (`BPCC SWO`: `4.44` BLEU-4 / **`17.94` ROUGE-L**).
    - `iSign` (ISL): No-Pretrain `0.64` BLEU-4 / `1.45` ROUGE-L; Prior SOTA (`GloFE`) `0.55` BLEU-4 / `8.88` ROUGE-L; `POSESTITCH-SLT (BPCC SWO)` **`3.43` BLEU-4** / **`14.41` ROUGE-L**.
    - Unseen Synthetic Splits: `47` (`BPCC-ASL`), `55` (`BPCC-ISL`), `93` (`BLIMP-ISL`), `97` (`BLIMP-ASL`) BLEU-4.
- **Explicit Pitfalls & Failure Modes:**
  1. **Lexical Repetition Hallucinations:** Qualitative outputs exhibit phrase/token stuttering loops (e.g., reference *"That's called sympathetic magic"* $\rightarrow$ prediction *"It's called a magic magic magic"*), attributed to synthetic stitching noise and repetitive frame patterns.
  2. **Spoken-to-Signed Grammar Gap:** Stitching in English word order (SWO) omits native sign syntax, spatial indexing, role shifts, and grammatical non-manual markers (NMMs), capping naturalness.
  3. **Severe Template Vocabulary Bottleneck:** Intersecting formal grammar templates (BLiMP) with isolated sign dictionaries collapses usable vocabulary to ~`504–508` words (`419–435` unique words in final synthetic sets); mining natural bitext (`BPCC` at `>90%` coverage) is required to scale lexical breadth (`3,152` and `1,943` dictionary-matched words).
  4. **Articulation Speed & Domain Shift Degradation:** Failing to downsample slow isolated dictionary clips ($x = \bar{T}_{\text{gen}} / \bar{T}_{\text{real}}$) or pretraining on semantically out-of-domain sentences degrades downstream BLEU (`2.88` vs. `4.00`).

---

## 6. Direct Adaptation Checklist for LSC (3D Keypoints + M2M100 T2G + Qwen S2T)
- [ ] **Lift 76-Keypoint Topology to 3D `(T, 76, 3)` (`228`-D) & Add Canonical Normalization:**
  - Retain the paper's `76`-landmark selection (`42` hands + `11` upper body + `23` face), expanding each frame from `(76, 2)` to `(76, 3)` (`228`-D flattened).
  - Keep the $\tau_{\text{conf}} = 0.8$ nearest-valid-frame temporal interpolation, but explicitly implement 3D canonical normalization (mid-shoulder/pelvis origin centering, shoulder-line yaw alignment to the $XY$-plane, and shoulder-width bone-length scaling) since POSESTITCH-SLT leaves normalization formulas unspecified.
- [ ] **Adapt Clip Selection & Boundary Cropping for Continuous `.eaf` Gloss Slices:**
  - Unlike isolated WLASL/CISLR videos, `.eaf` slices cut from continuous LSC recordings contain co-articulation bleed-in/bleed-out from adjacent signs.
  - Implement velocity/energy-based boundary trimming (`alpha_crop`) at slice edges to strip transition tails, store multiple `.eaf` instances per gloss, and select clip instances that minimize endpoint Euclidean/velocity discontinuity $\Delta p = \|x_{\text{end}}^{(i)} - x_{\text{start}}^{(i+1)}\|_2$ across consecutive glosses.
  - Explicitly implement linear/cubic Hermite transition interpolation (`U_stitch` frames) and a low-pass Butterworth filter (`order = 4`, `cutoff ~ 6–8 Hz` at `25–30 fps`) to fill the unspecified Bulas-Cruz smoothing step.
- [ ] **Use M2M100 T2G Gloss Order Instead of Spoken Catalan/Spanish SWO:**
  - POSESTITCH-SLT showed SWO beats RWO (`3.43` vs. `2.51` BLEU-4) despite spoken-vs-signed word order mismatch. Replace spoken-order stitching with **M2M100 Text-to-Gloss (T2G)** predicted LSC gloss sequences so stitched 3D trajectories follow native LSC syntax rather than Catalan/Spanish word order.
- [ ] **Corpus Mining, Length Matching & SBERT Domain Filtering:**
  - Translate large Catalan/Spanish corpora via M2M100 T2G, retain sentences with **$>90\%$ gloss coverage** in the `.eaf` dictionary (applying Catalan/Spanish lemmatization fallback before dropping OOV glosses), and concatenate short utterances (`< 8` glosses) to match the target LSC utterance length distribution.
  - Filter/weight synthetic pairs using multilingual SBERT (`paraphrase-multilingual-MiniLM-L12-v2`) cosine similarity against target LSC domain transcripts to capture the `+1.12` BLEU-4 domain-alignment gain.
- [ ] **Calibrate Frame Subsampling & Linear Annealing for Qwen S2T:**
  - Recompute $x = \text{round}(\bar{T}_{\text{gen}} / \bar{T}_{\text{real}})$ on stitched `.eaf` sequences (expect $x \approx 1\text{–}2$ rather than $3\text{–}4$ since continuous `.eaf` slices already match natural signing speed) alongside stochastic stride jitter $s \in \{1, 2, 3\}$.
  - Train the pose projector + **Qwen S2T** decoder using the single-stage linear annealing schedule ($p_{\text{real}}(t) = \min(0.85, \frac{0.85}{T_{\text{anneal}}} t)$) instead of disjoint pretraining, and enforce `repetition_penalty > 1.1` / `no_repeat_ngram_size = 3` during Qwen beam decoding to prevent the paper's observed token-repetition hallucinations.