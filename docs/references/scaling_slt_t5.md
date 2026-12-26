# Scaling Sign Language Translation (Zhang et al., 2024): Implementation Reference
- **Citation & Code:** Biao Zhang, Garrett Tanzer, Orhan Firat (Google DeepMind / Google). *Scaling Sign Language Translation*, arXiv:2407.11855v1 [cs.CL], July 2024. Built on `T5X` / `SeqIO` (no standalone repository released).
- **Core Relevance to LSC Stitching:**
  - **Architectural Contrast (Gloss-Free Continuous vs. Gloss-Stitched):** This paper eliminates glosses and discrete pose stitching entirely, training sequence-to-sequence `(m/By)T5` models directly on continuous MediaPipe landmark streams (`(T, 255)`). Consequently, pose-stitching primitives (rest-pose cropping, transition interpolation, low-pass filtering) are **not defined here** and must be sourced from isolated-to-continuous synthesis literature, while this paper provides the downstream **landmark-to-text scaling, multi-task mixing, and synthetic-vs-real tagging** blueprint.
  - **Direct LSC & Catalan Resource Confirmation:** The paper's `YT-Full` corpus already contains **Catalan Sign Language (`csc`: 114.8 hours, 11.8K clips, 1.7K videos)** and `MT-Large` contains **Catalan (`ca`: 686.2K parallel sentences from MADLAD-400)**, proving cross-lingual landmark-to-Catalan transfer is viable at scale.
  - **Synthetic Data Tagging & Co-Training Ratios:** Provides exact control-token tagging (`<aug>`) to prevent synthetic translation noise from degrading real-data fidelity, alongside an optimal text-to-text co-training sampling ratio (`p_mt = 0.9`) directly adaptable to `Qwen` S2T + `M2M100` T2G curricula.

## 1. Input Representation & Skeleton Normalization
- **Keypoint Topology & Dimensionality:**
  - Extracts simplified **MediaPipe Holistic** landmarks per frame, flattened into a **`255`-dimensional float vector** `(T, 255)` (inherits exact landmark subset and coordinate normalization from Uthus et al., 2024 / *YouTube-ASL*; specific joint index splits and 2D vs. 3D `z`-retention are not re-specified in this paper).
  - *Note on Privacy/Anonymization:* Raw RGB frames are discarded; simplified landmarks are used exclusively as the visual modality.
- **Confidence Thresholds & Missing-Keypoint Interpolation:**
  - **Not specified in paper** (delegated to upstream YouTube-ASL MediaPipe Holistic preprocessing; no explicit confidence cutoff or temporal gap-filling equations are reported).
- **Spatial / Canonical Normalization:**
  - **Not specified in paper** beyond stating each frame is converted to a "255-dimensional normalized vector" (inherits torso/shoulder-width centering and scaling from YouTube-ASL [45]).
- **Temporal Subsampling & Sequence Length Constraints:**
  - **Frame Decimation:** Keep source video native FPS, then **discard every second frame** (`temporal_stride = 2`) for compute efficiency.
  - **Window Cropping:** During pretraining, randomly sample a continuous clip of duration **$N = 34\text{ seconds}$** (at ~15 FPS post-decimation, $34 \times 15 = 510$ frames).
  - **Hard Sequence Caps:** `max_landmark_len = 512` frames, `max_text_input_len = 512` tokens, `max_text_output_len = 512` tokens.
  - **Encoder Projection:** Landmark sequence $X \in \mathbb{R}^{T \times 255}$ ($T \le 512$) is mapped via a single **learned linear projection layer** $W_{\text{proj}} \in \mathbb{R}^{255 \times d_{\text{model}}}$ and concatenated directly with embedded task-prompt tokens before entering the Transformer encoder.

## 2. Vocabulary Lookup, Clip Selection & OOV Handling
- **Gloss-to-Clip Mapping:**
  - **N/A (100% Gloss-Free Pipeline):** Models map directly from continuous landmark sequences to spoken-language text without gloss supervision, sign dictionaries, or multi-instance clip disambiguation.
- **Vocabulary Overlap Filtering Thresholds:**
  - **None (Unfiltered Web Scale):** Unlike YouTube-ASL [45] and YouTube-SL-25 [44], this paper **removes all manual and heuristic quality/vocabulary filtering** during pretraining (`YT-ASL`: ~2,800 hrs / 285.2K clips; `YT-Full`: ~6,600 hrs across ~80 sign languages), tolerating misaligned or noisy captions.
- **OOV Handling & Tokenization Strategy:**
  - **Byte-Level Tokenization (`ByT5`):** Replaces subword vocabularies (`T5`/`mT5` SentencePiece) with UTF-8 byte sequences (`ByT5`, vocab size 256 + special tokens).
  - **Empirical Justification:** Eliminates OOV tokens completely across 42+ spoken languages and fingerspelled entities, and **reduces the sequence-length modality gap** between dense frame sequences ($T \le 512$) and target text sequences (bytes are ~4–5x longer than subwords, matching frame granularity). `ByT5-Base` outperforms `T5-Base` and `mT5-Base` by **+5.5 to +20.0 BLEURT** in pretraining (Table 2).

## 3. Pose Stitching & Temporal Smoothing Algorithm
- **Discrete Sign Stitching (`alpha_crop`, `U_stitch`, Butterworth Filtering):**
  - **Not applicable / Not performed in paper:** Because training uses continuous YouTube clips and pre-segmented benchmark sentences, there is no boundary rest-pose cropping, transition interpolation, or low-pass signal filtering.
- **Clip-Level Slicing & Temporal Alignment Supervision (Paper's Substitute):**
  - **Random Clip Slicing (`N = 34s`):** Given an untrimmed video with timed captions $\{(S_i, E_i, \text{Cap}_i)\}$, sample a random $34\text{s}$ window $[t_{\text{start}}, t_{\text{start}} + 34]$. Retain only captions **fully covered** within the window ($t_{\text{start}} \le S_i$ and $E_i \le t_{\text{start}} + 34$).
  - **Task Prompt Formulation (Figure 2a):**
    - **Core SLT:** `<slt> <sign_lang> <tgt_lang> [clip_frames]` $\rightarrow$ `Cap_i Cap_{i+1} ... Cap_j`
    - **Timestamp Alignment (`4%` mixture weight):** `<agn> <sign_lang> <tgt_lang> [clip_frames]` $\rightarrow$ `S_i E_i Cap_i S_{i+1} E_{i+1} Cap_{i+1} ... S_j E_j Cap_j` (timestamps formatted in seconds, e.g., `7.30 sec`, `15.39 sec`). Forces the encoder to localize sign boundaries temporally without glosses.
- **Frame-Rate Matching & Resampling:**
  - Uniform `stride = 2` frame dropping on native video FPS; no dynamic duration warping or FPS normalization across datasets.

## 4. Synthetic Corpus Construction & Training Curriculum
- **Synthetic One-to-Many SLT Generation (`Augmented SLT`):**
  - **Mechanism:** Translate ground-truth spoken-language video captions into $K$ target spoken languages using an off-the-shelf MT model (`MADLAD-MT-3B`) at the **caption/sentence level**.
    - `Aug-YT-ASL`: English captions translated into 41 `MT-Large` languages $\rightarrow$ 43-way multilingual SLT.
    - `Aug-YT-Full`: Non-English SL captions translated into English $\rightarrow$ 3-way multilingual SLT.
  - **Source Tagging Control Token (`<aug>`):** Synthetic pairs are explicitly prefixed with `<aug> <slt> <sign_lang> <tgt_lang>` (following Caswell et al., 2019 tagged back-translation) so the decoder separates synthetic/machine-translated targets from organic `<slt>` targets.
  - **Sampling Rule:** During training on `Augmented SLT`, uniformly sample one target language per example at each optimization step.
- **Word-Order Strategies:**
  - **N/A for sign glosses** (gloss-free). Spoken-language targets preserve native target-language word order via MT translation.
- **Multi-Task Training Curriculum & Sampling Schedule:**
  - **Text-to-Text MT Co-Training (`<mt>`):** Mix parallel text data from `MADLAD-400` (`MT-Small`: 11 languages; `MT-Large`: 41 languages) using **temperature sampling with $T = 5$** ($p_l \propto |D_l|^{1/5}$) to balance high- and low-resource spoken languages.
  - **Optimal MT Mixing Ratio ($p_{mt}$):** Sweeping $p_{mt} \in [0.3, 0.9]$ establishes **$p_{mt} = 0.9$** (90% text MT steps, 10% SLT/alignment steps) as optimal across both `YT-ASL` and `YT-Full` (Figures 4 & 6; Table 3). High $p_{mt}$ both maximizes cross-lingual transfer and **accelerates wall-clock training throughput** (text loading avoids landmark I/O bottlenecks).
  - **MT Directionality Rule:** Training with `En -> X` or bidirectional `En <-> X` MT data is critical for target-language generation; `X -> En` alone destabilizes or degrades zero-shot `SL -> X` translation (Table 3).
  - **Two-Stage Training Schedule (Appendix A.1):**
    1. **Stage 1 — Multi-Task Pretraining:** Optimizer `Adafactor`, constant `lr = 1e-3`, `batch_size = 256`, up to `1,000,000` steps (7–20 days on 64–128 TPU-v3 cores). Mixture: `90%` MT (`<mt>`) + `10%` [96% SLT/Aug-SLT (`<slt>`/`<aug>`) + 4% Alignment (`<agn>`)].
    2. **Stage 2 — Downstream Finetuning:** Optimizer `Adafactor`, constant `lr = 5e-4`, `batch_size = 32`, up to `50,000` steps (2–5 days on 16–32 TPU-v3 cores) on sentence-aligned `(landmark_segment, target_text)` pairs only (`<slt>` task only; alignment and MT dropped).
  - **Inference:** Beam search with `beam_size = 5`.

## 5. Evaluation Metrics & Known Pitfalls
- **Evaluation Metrics & Protocol:**
  - **Primary Metric:** **BLEURT** (neural metric; correlates best with human judgment).
  - **Secondary Metrics:** Detokenized **BLEU** and **ChrF** (BLEU used for dev checkpoint selection due to BLEURT inference latency).
  - **Pretraining-to-Finetuning Predictive Validity (Table 6 Spearman $\rho$):**
    - `BLEURT`: $\rho = 0.578$ ($p < 0.01$) — reliable proxy during pretraining.
    - `BLEU`: $\rho = 0.347$ (not statistically significant at $p < 0.05$).
    - `ChrF`: $\rho = 0.186$ (not statistically significant).
- **Reported Benchmark Deltas (Table 8 — Model 8 `YT-Full + Aug-YT-ASL&MT-Large + ByT5-XL` vs. Previous SOTA):**
  - `How2Sign` (ASL $\rightarrow$ En): **21.06** vs. 18.10 BLEU | **55.69** vs. 50.80 BLEURT.
  - `Elementary23` (GSS $\rightarrow$ El): **25.65** vs. 5.69 BLEU | **56.94** BLEURT.
  - `WMT23 LIS-CH` (LIS-CH $\rightarrow$ It): **14.93** vs. 5.20 BLEU | **51.94** vs. 25.20 BLEURT.
  - `WMT23 LSF-CH` (LSF-CH $\rightarrow$ Fr): **18.77** vs. 7.00 BLEU | **41.14** vs. 18.80 BLEURT.
  - `WMT23 DSGS SRF` (DSGS $\rightarrow$ De): **2.80** vs. 0.30 BLEU | **33.94** vs. 24.60 BLEURT.
  - `WMT23 DSGS SS` (DSGS $\rightarrow$ De): **18.17** vs. 7.50 BLEU | **57.96** vs. 37.70 BLEURT.
- **Explicit Pitfalls, Biases & Failure Modes:**
  1. **Model Scaling Inversion Under Data/Language Bottlenecks:** Scaling parameters without scaling languages/data *degrades* performance (`YT-Full` pretraining on How2Sign: `ByT5-Base` 582M gets **37.13 BLEURT** vs. `ByT5-Large` **22.61** and `ByT5-XL` 3.74B **29.59**; Table 2). `XL` only beats `Base` when capacity is saturated by 42+ languages (`Aug-YT-Full + MT-Large`: `Base` 39.85 $\rightarrow$ `XL` **48.05 BLEURT**; Table 4).
  2. **Pretraining Metric Deception:** Adding `Aug-YT-ASL + MT-Large` *lowers* zero-shot pretraining BLEURT on How2Sign (`37.13` $\rightarrow$ `22.41`, Table 9), yet produces the **highest downstream finetuned score** (`55.69`, Table 8) due to clip-vs-sentence domain mismatch. Never discard a pretrained checkpoint solely on un-finetuned BLEU/ChrF.
  3. **Multilingual Finetuning Negative Transfer:** Joint multilingual finetuning across all 6 benchmarks (Model 9) drops average performance by **-1.22 BLEURT** (`49.60` $\rightarrow$ `48.38`) compared to single-pair finetuning (Model 8), though it boosts ultra-low-resource pairs (`LIS-CH`: `51.94` $\rightarrow$ `54.54`).
  4. **Document-Level Discourse Loss:** Caption-by-caption MT augmentation ignores cross-caption context, breaking coreference and discourse coherence across consecutive segments.
  5. **Metric Disagreement:** `BLEU`/`ChrF` frequently rank checkpoints opposite to `BLEURT` (e.g., Model 4 beats Model 5 on ChrF `38.31` vs `37.38`, while Model 5 beats Model 4 on BLEURT `42.47` vs `40.91`).

## 6. Direct Adaptation Checklist for LSC (3D Keypoints + M2M100 T2G + Qwen S2T)
- [ ] **Flatten & Project 3D Keypoints `(T, J, 3)` to Match Encoder Budget:**
  - Reshape normalized 3D LSC skeletons `(T, J, 3)` $\rightarrow$ `(T, 3J)` (e.g., 85 holistic joints $\times 3 = 255\text{D}$, matching this paper's exact input width) and pass through a linear projection `nn.Linear(3 * J, d_qwen)` + temporal positional embeddings.
  - Apply **`stride = 2` frame decimation** (if source `.eaf` / MediaPipe pose FPS $\ge 25\text{–}30\text{ Hz}$) and enforce **`max_frames = 512`** (~34s max clip) to keep Qwen cross-attention/prefix sequence lengths tractable.
- [ ] **Tag Synthetic Stitched Clips with `<aug>` Control Tokens:**
  - Do **not** mix stitched pose sequences (`M2M100 T2G` $\rightarrow$ pose stitcher) indistinguishably with real continuous `.eaf` slices. Prefix stitched training examples with a dedicated `<aug>` control token (e.g., `<aug> <lsc> <ca>`) and real continuous `.eaf` segments with `<slt> <lsc> <ca>` so `Qwen` learns to discount coarticulation/boundary artifacts at inference time.
- [ ] **Co-Train Qwen S2T with Text-Only Catalan MT/T2G Data (`p_mt` Annealing/Mixing):**
  - Instead of training `Qwen` solely on scarce LSC pose-text pairs, co-train with text-only parallel data (`es <-> ca`, `en <-> ca` from MADLAD-400 `ca` 686.2K pairs, plus `Catalan <-> LSC Gloss` pairs from `M2M100` T2G). Use a high text sampling ratio (`p_mt` $\in [0.7, 0.9]$ during Stage 1 pretraining, dropping to `0.0` in Stage 2 `.eaf` finetuning) to anchor Catalan fluency and prevent catastrophic forgetting.
- [ ] **Add Timestamp/Span Alignment Auxiliary Objective (`<agn>`) on `.eaf` Annotations:**
  - Leverage your continuous `.eaf` annotation boundaries to construct `4%–10%` `<agn>` training samples where `Qwen` predicts `[start_sec, end_sec, gloss_or_caption]` for multi-sign windows. This forces the pose encoder to attend to true sign transitions rather than overfitting to stitched boundary artifacts.
- [ ] **Guard Against Model Over-Scaling & Token Granularity Mismatch:**
  - Because `ByT5-Base` (582M) beat `ByT5-XL` (3.74B) on single-language SLT due to modality-gap overfitting, avoid jumping straight to an oversized `Qwen` backbone (e.g., 14B/32B) on limited LSC data; benchmark `Qwen-1.5B / 3B / 7B` with frozen or LoRA-adapted LLM layers and a trainable pose adapter first.
  - Note that `Qwen`'s subword tokenizer produces ~4x shorter sequences than `ByT5` bytes; consider temporal pooling/conv1d downsampling (`stride = 2` or `4`) in the pose adapter so frame sequence length closely matches subword token length.
- [ ] **Use BLEURT (Multilingual `BLEURT-20`) Over BLEU for Model Selection:**
  - Compute `BLEURT-20` on the real `.eaf` validation split (never stitched validation data) for final checkpoint selection; `BLEU` has weak correlation ($\rho = 0.347$) with downstream SLT quality and penalizes valid Catalan syntactic paraphrases.