# Sign Stitching (Walsh et al., 2024): Implementation Reference
- **Citation & Code:** Harry Walsh, Ben Saunders, Richard Bowden (2024), *Sign Stitching: A Novel Approach to Sign Language Production*, CVSSP, University of Surrey (`arXiv:2405.07663v2`). Code/demos: `https://github.com/walsharry/Sign_Stitching_Demos`
- **Core Relevance to LSC Stitching:**
  - Provides a 7-step kinematic and frequency-domain stitching pipeline that concatenates discrete dictionary pose clips into continuous, expressive 3D sign sequences without "regression to the mean".
  - Empirically proves that dictionaries sliced from **continuous signing corpora** outperform **isolated sign** dictionaries on downstream back-translation (`+3.55` BLEU-4 on PHOENIX14T), directly validating `.eaf` continuous slice dictionaries for LSC.
  - Defines explicit mathematical rules for dominant-wrist rest-pose cropping, velocity-bounded linear transition interpolation, and 4th-order Butterworth low-pass prosody smoothing.

## 1. Input Representation & Skeleton Normalization
- **Keypoint Topology & Dimensionality:**
  - Raw 2D skeletons are extracted via **MediaPipe** and uplifted to **3D** using forward kinematics (FK) + neural network optimization solving for joint angles $J_a$ (following Ivashechkin et al., 2023).
  - **Sign Dictionary ($DS$):** $DS = [S_1, S_2, \dots, S_{N_s}]$, where each clip is stored as a joint-angle trajectory $S_i = (a_1, a_2, \dots, a_{U_s})$ with $a_t \in \mathbb{R}^{J_a}$ and $U_s$ frames.
  - **Canonical 3D Pose ($P$):** In Step 2, FK maps $S_n \in \mathbb{R}^{U_s \times J_a}$ onto a single canonical skeleton to produce 3D coordinates $P = (p_1, p_2, \dots, p_{U_s})$, $p_u \in \mathbb{R}^{J \times D}$ ($J$ joints, $D = 3$).
  - **Facial Expression Dictionary ($DF$):** $DF = [F_1, F_2, \dots, F_{N_f}]$, where $F_i \in \mathbb{R}^{U_f \times J \times D}$ represents 3D face mesh sequences decoded from a discrete Noise Substitution Vector Quantization (NSVQ) codebook ($F_i^z \in \mathbb{R}^{U_f \times H}$).
  - **Confidence Thresholds & Missing-Keypoint Interpolation:** Not specified in the main paper (deferred to MediaPipe / Ivashechkin et al. preprocessing and supplementary material).
- **Spatial / Canonical Normalization:**
  - **Origin Centering:** Translate the skeleton so the midpoint of the hips sits at $(0, 0, 0)$.
  - **Plane Alignment:** Rotate the skeleton so the shoulders are fixed on the $y$-plane (eliminating torso yaw/roll across dictionary signers).
  - **Bone-Length Invariance:** Storing clips as joint angles $a_t \in \mathbb{R}^{J_a}$ and projecting them onto one fixed canonical skeleton guarantees uniform limb lengths across multi-signer clips.
  - **Face Normalization:** Each face mesh sequence is resampled to fixed length $U_f$, scaled to a constant size, rotated so average gaze/head orientation points directly forward, and later rigidly shifted and rotated onto the canonical body head anchor (Step 4).

## 2. Vocabulary Lookup, Clip Selection & OOV Handling
- **Gloss-to-Clip Mapping:**
  - Given predicted gloss sequence $Y = (y_1, y_2, \dots, y_G)$, look up matching gloss tags in $DS$.
  - **Isolated vs. Continuous Dictionary Modes:** Paper benchmarks dictionaries built from (1) isolated citation signs vs. (2) clips sliced from continuous corpora using ground-truth `.eaf`/gloss timing boundaries. Continuous slices consistently outperform isolated signs on back-translation (see Section 5).
  - **Multi-Instance Disambiguation:** Not specified in the main paper (referenced to supplementary material).
- **OOV Fallback Cascade (Step 1):**
  1. **Exact Match:** Direct lookup of query gloss $y_q$ in $DS$ gloss tags.
  2. **Lemmatization & Formatting:** If missing, lemmatize and normalize/format $y_q$, then re-query $DS$.
  3. **Word Embedding Cosine Similarity:** If still OOV, embed $y_q$ and all dictionary gloss tags $DS_j^v$ using a pretrained word embedding model $\epsilon(\cdot)$ and select $S = DS[j_{sub}]$:
     $$j_{sub} = \arg\max_{j} \left( \frac{\epsilon(y_q) \cdot \epsilon(DS_j^v)}{\|\epsilon(y_q)\|_2 \cdot \|DS_j^v\|_2} \right)$$
     *(Example reported: `RUHRGEBIET` [Ruhr area] $\rightarrow$ `LANDSCHAFT` [landscape]).*
- **Vocabulary Overlap Filtering Thresholds:** Not used/specified (this paper targets SLP generation rather than filtering S2T training corpora by in-vocabulary ratio).

## 3. Pose Stitching & Temporal Smoothing Algorithm
An encoder-decoder Transformer first predicts $p(Y, D, \mathcal{F}^t, C \mid X)$: glosses $Y=(y_1,\dots,y_G)$, per-gloss target durations $D=(d_1,\dots,d_G)$ in frames, per-gloss discrete face tokens $\mathcal{F}^t=(f_1^t,\dots,f_G^t)$, and sequence-level low-pass filter cutoff $C$ (in Hz, predicted via mean pooling over decoder time steps + linear layer).

**7-Step Stitching Pipeline (Section 3.2):**
1. **Dictionary Lookup & OOV Substitution:** Retrieve joint-angle clips $S_i \in \mathbb{R}^{U_s \times J_a}$ from $DS$ (exact $\rightarrow$ lemma $\rightarrow$ cosine similarity) and face meshes $F_i \in \mathbb{R}^{U_f \times J \times D}$ from $DF$.
2. **Canonical Skeleton Projection:** Apply FK to convert $S_n \in \mathbb{R}^{U_s \times J_a}$ into 3D poses $P \in \mathbb{R}^{U_s \times J \times 3}$ centered at the hip midpoint with shoulders aligned to the $y$-plane.
3. **Boundary Rest-Pose Cropping:**
   - Track the **wrist keypoint $T$ of the signer's dominant hand** and compute frame-to-frame Euclidean displacement $P^\Delta = (p_2^\Delta, p_3^\Delta, \dots, p_{U_s}^\Delta)$.
   - Crop leading rest-pose frames at $\text{index}_{start}$ once cumulative dominant-wrist travel reaches threshold fraction $\alpha_{crop}$ of total clip travel:
     $$\text{index}_{start} = \arg\max_{u} \left( \sum_{k=1}^{u} P_k^\Delta - \alpha_{crop} \cdot \sum_{k=1}^{U_s} P_k^\Delta \right)$$
     *(Note: In the paper's notation, this selects the threshold-crossing boundary index $u$; exact numeric values for $\alpha_{crop}$ and minimum retained frames are omitted from the main text and placed in supplementary material).*
   - Reverse the frame order and apply the identical rule to find $\text{index}_{end}$ and crop trailing rest-pose frames.
4. **Per-Sign Duration Resampling & Face Attachment:**
   - Resample each cropped sign clip and its corresponding face sequence $F_i$ to predicted duration $d_i$ frames via **linear interpolation** (upsampling or downsampling).
   - Rigidly shift and rotate the resampled face mesh onto the canonical body skeleton.
5. **Smart Stitching (Velocity-Bounded Transition Interpolation):**
   - Compute 3D Euclidean distance $\Delta$ between the dominant hand's final position in sign $m$ and initial position in sign $m+1$.
   - Solve for transition frame count $U_{stitch}$ such that transition speed is bounded by the end velocity of sign $m$ and start velocity of sign $m+1$ ($V_{min} = \min(v_{\text{end},m}, v_{\text{start},m+1})$, $V_{max} = \max(v_{\text{end},m}, v_{\text{start},m+1})$):
     $$U_{stitch} = \arg\min_{u} \left( V_{min} < \frac{\text{fps} \cdot \Delta}{u} < V_{max} \right)$$
   - **Tie-Breaking Rule:** When multiple integer values of $u$ satisfy the inequality, select $U_{stitch}$ that **minimizes the standard deviation** between the start and end velocities.
   - Generate the $U_{stitch}$ intermediate frames across all joints via **linear interpolation**.
6. **Concatenation & Global Duration Resampling:**
   - Concatenate all cropped/resampled signs and interpolated transition frames into a single sequence.
   - Sum all predicted gloss durations ($\sum_{i=1}^G d_i$) and globally resample the concatenated sequence to match that exact total frame length (absorbing frames added during Step 5).
7. **Post-Stitching Frequency-Domain Filtering:**
   - Apply a **4th-order ($N=4$) low-pass Butterworth filter** independently to each keypoint coordinate trajectory over time.
   - Cutoff frequency $C \in [1, 25]\text{ Hz}$ (the $-3\text{ dB}$ attenuation point, $\omega_c = 2\pi C$) is applied in discrete time via the bilinear transform of:
     $$H(z) = \left( 1 + \left( \frac{z}{e^{j \cdot \omega_c}} \right)^{2N} \right)^{-1}$$
   - **Ground-Truth Cutoff $C$ Calibration (for training the predictor):** Stitch ground-truth signs $P_{stitch}$, sweep cutoffs over $1\text{–}25\text{ Hz}$, compute Fourier transform frequency intersection $|FT(P) \cap FT(P_{stitch})|$ and set difference $|FT(P) \setminus FT(P_{stitch})|$, fit parametric splines to both, and choose $C$ maximizing intersection while minimizing set difference (compensating for non-ideal Butterworth roll-off below $C$).

## 4. Synthetic Corpus Construction & Training Curriculum
- **Scope Boundary in Paper:** Walsh et al. (2024) addresses **Text-to-Sign (SLP)** evaluated via a **frozen pretrained Sign Language Transformer (SLT)** back-translator; it does **not** train an S2T model on synthetic pose data, nor does it define sentence-length matching, domain similarity filtering, word-order permutation experiments, or synthetic-to-real sampling annealing schedules.
- **Training Supervision & Dictionary Construction Used in Paper:**
  - **T2G + Prosody Multi-Task Objective:**
    $$L_{total} = \lambda_y \sum_{i=1}^{Y} \hat{y}_i \log(y_i) + \lambda_f \sum_{i=1}^{\mathcal{F}} \hat{F}_i \log(F_i) + \lambda_d \frac{1}{n} \sum_{i=1}^{n} (d_i - \hat{d}_i)^2 + \lambda_C (C - \hat{C})^2$$
  - **NSVQ Facial Codebook Objective:** Trained with MSE on 3D face coordinates plus Progressive Transformer counter supervision:
    $$L_{Face} = \frac{1}{U_f} \sum_{u=1}^{U_f} \left( (f_u - \hat{f}_u)^2 + \lambda_{CN}(c_u - \hat{c}_u)^2 \right)$$
  - **Dictionary Source Trade-off:** Continuous corpus slices (extracted via ground-truth gloss start/end timestamps) preserve natural coarticulation and lexical variants, outperforming isolated citation dictionaries across all three benchmark corpora (PHOENIX14T, mDGS, BSLCPT).

## 5. Evaluation Metrics & Known Pitfalls
- **Evaluation Protocols:**
  - **Back-Translation (Extrinsic Semantic Fidelity):** Pass generated pose sequence $P$ through a pretrained SLT model (Camgoz et al., 2020) and compute **BLEU-1..4**, **ROUGE**, and **chrF** against ground-truth spoken text (with real `GT` poses defining the upper bound).
  - **DTW-MJE (Intrinsic Kinematic Distance):** Dynamic Time Warping Mean Joint Error between generated poses $P$ and ground-truth poses $P_{GT}$.
  - **Human / Deaf Perceptual Study:** Poses rendered via SignGAN (since raw skeletons reduce Deaf comprehension). 87.5% preferred Sign Stitching over Progressive Transformer (12.5% no preference); 100% confirmed Butterworth filtering improved realism; 37.5% had no preference on duration resampling alone.
- **Reported Test Set Deltas (T2P / G2P):**
  - **PHOENIX14T (Test):**
    - `GT` (upper bound): `DTW-MJE 0.000` | `BLEU-1 32.41` | `BLEU-4 11.32` | `chrF 33.84` | `ROUGE 32.96`
    - `PT + GN` (regression baseline): `DTW-MJE 0.191` | `BLEU-1 11.45` | `BLEU-4 4.04` | `chrF 19.09` | `ROUGE 14.52`
    - `PoseVQ-DDM` (VQ diffusion): `DTW-MJE 0.116` | `BLEU-1 16.11` | `BLEU-4 7.50`
    - `Stitching T2P (Isolated)`: `DTW-MJE 0.594` | `BLEU-1 22.78` | `BLEU-4 3.12` | `chrF 24.27` | `ROUGE 21.30`
    - `Stitching T2P (Continuous)`: `DTW-MJE 0.572` | `BLEU-1 25.14` | `BLEU-4 6.67` | `chrF 29.50` | `ROUGE 26.49`
    - `Stitching G2P (Continuous)`: `DTW-MJE 0.587` | `BLEU-1 23.58` | `BLEU-4 5.95` | `chrF 28.85` | `ROUGE 24.84`
  - **mDGS (Test):** `PT + GN` (`DTW-MJE 0.2245`, `BLEU-1 7.18`, `BLEU-4 0.01`, `ROUGE 8.38`) vs. `Stitcher (Continuous)` (`DTW-MJE 0.637`, `BLEU-1 18.64`, `BLEU-4 0.39`, `ROUGE 21.80`; `GT` `BLEU-1 20.87`).
  - **BSLCPT (Test):** `PT + GN` (`DTW-MJE 0.267`, `BLEU-1 4.96`, `BLEU-4 0.00`, `ROUGE 8.82`) vs. `Stitcher (continuous)` (`DTW-MJE 0.575`, `BLEU-1 16.99`, `BLEU-4 0.41`, `ROUGE 20.65`; `GT` `BLEU-1 17.30`).
- **Known Pitfalls & Failure Modes:**
  - **DTW-MJE "Regression to the Mean" Trap:** Stitched sequences exhibit *higher* (worse) DTW-MJE (`0.572–0.637`) than regression/VQ baselines (`0.116–0.288`) because direct regression minimizes framewise MSE by collapsing trajectories toward an under-articulated mean pose, whereas dictionary stitching retains full spatial amplitude and lexical variance. Never use DTW-MJE as the primary selection metric for stitching hyperparameters.
  - **Isolated-to-Continuous Lexical Gap:** Using isolated citation signs instead of continuous corpus slices severely degrades higher-order n-grams (`BLEU-4` drops from `6.67` to `3.12` on PHOENIX14T) due to missing coarticulation and lexical variant mismatch.
  - **Higher N-Gram (BLEU-3/4) Ceiling vs. Multi-Sign VQ:** Single-gloss stitching trails `PoseVQ-DDM` on BLEU-3/4 (`6.67` vs. `7.50` on PHOENIX14T) because VQ tokens encode multi-gloss sub-units capturing cross-sign coarticulation, whereas linear interpolation between discrete clips is purely kinematic.
  - **Non-Manual Marker Mismatch:** Splicing clips from different sentences carries over source-context facial expressions (or lacks them entirely in isolated clips). Per-gloss NSVQ face replacement partially mitigates this, but cannot model multi-gloss grammatical non-manual scopes (e.g., negation, questions).
  - **Multi-Task T2G Penalty:** Jointly predicting $(Y, D, \mathcal{F}^t, C)$ slightly lowers T2G BLEU-4 compared to gloss-only T2G (`18.11` vs. `19.10` on PHOENIX14T test).

## 6. Direct Adaptation Checklist for LSC (3D Keypoints + M2M100 T2G + Qwen S2T)
- **1. 3D Canonical Normalization on `(T, J, 3)` Clips:**
  - Skip 2D-to-3D angle uplifting since LSC keypoints are already 3D `(T, J, 3)`, but apply Step 2's spatial canonicalization to every `.eaf` dictionary slice before caching: center hip midpoint $(p_{\text{L\_hip}} + p_{\text{R\_hip}})/2$ at $(0,0,0)$, rotate torso around the vertical axis so shoulders lie in a canonical plane, and rescale limb segments to a reference skeleton template so cross-signer `.eaf` concatenations do not exhibit bone-length jumps.
- **2. Continuous `.eaf` Dictionary Construction & Conservative Cropping:**
  - Prioritize continuous `.eaf` gloss slices over isolated LSC dictionary videos (validated by the `+3.55` BLEU-4 continuous advantage).
  - Because continuous `.eaf` annotations already trim idle rest poses and preserve coarticulation, set $\alpha_{crop}$ conservatively (sweep $\alpha_{crop} \in [0.02, 0.10]$) and enforce a hard minimum retained clip length (e.g., $\ge 4\text{–}6$ frames) so short LSC function signs are not cropped to zero.
- **3. Adapting M2M100 T2G (Gloss-Only Output) to Steps 4–7:**
  - Because M2M100 outputs gloss sequences $Y$ without learned $D, \mathcal{F}^t, C$ heads:
    - **Duration ($d_i$):** Sample or use the empirical duration of the selected `.eaf` slice (optionally applying mild temporal jitter $\pm 10\text{–}15\%$ for data augmentation).
    - **OOV Fallback (Step 1):** Implement exact gloss match $\rightarrow$ Catalan/LSC gloss lemmatization/normalization $\rightarrow$ cosine similarity lookup using Spanish/Catalan word or subword embeddings.
    - **Transition Interpolation (Step 5):** Implement exact dominant-wrist Euclidean gap $\Delta$, velocity-bounded $U_{stitch} = \arg\min_u (V_{min} < \frac{\text{fps}\cdot\Delta}{u} < V_{max})$ with min-velocity-std tie-breaking, and linear joint interpolation.
    - **Butterworth Filter (Step 7):** Apply a 4th-order zero-phase low-pass Butterworth filter (`scipy.signal.butter(N=4, Wn=C, btype='low', fs=fps)` + `filtfilt`) with $C$ calibrated via Sec. 3.5 FT intersection/difference on real LSC `.eaf` sequences (or sampled from $[6, 15]\text{ Hz}$).
- **4. Handling Non-Manuals & Qwen S2T Synthetic Training:**
  - When stitching multi-context `.eaf` clips without an NSVQ facial codebook, either zero/neutralize upper-face landmarks or restrict S2T synthetic inputs to body + hand keypoints to prevent contradictory source-sentence facial expressions from poisoning Qwen S2T.
  - Because Walsh et al. provide no synthetic-to-real S2T curriculum, explicitly benchmark synthetic-to-real mixing ratios, M2M100 gloss-order preservation vs. word-order jitter, and filter synthetic sequences via a frozen real-LSC S2T back-translation oracle (never DTW-MJE).