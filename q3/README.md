# Q3: Which diseases does it catch, and which does it miss?

**Owner:** Diyanshu Kundu

**Short answer:** As groups, the **right side problem (RV)** and the **enlarged heart (DCM)** score clearly above healthy hearts. The **old heart attack (MINF)** only just does, and the **thick heart wall (HCM)** shows no clear difference. But only **35 of 115 patients (30%)** are flagged, so the model can't be relied on to find individual patients.

| File | What it does |
|---|---|
| `jepa-heart-q3.ipynb` | The whole Q3 pipeline with explanations and saved results. Blocks 1–10 are the team's shared data code, unchanged. Blocks 11–16 are mine |
| `results/acdc_jepa_clip_scores.csv` | One row per test clip and run: patient, group, slice, surprise score and pixel motion (6,120 rows) |
| `results/acdc_jepa_training_log.csv` | Healthy validation error for every run and epoch |
| `figures/` | The Q3 figures from our presentation |

---

## Method

1. **Data:** the team's shared ACDC clips (Blocks 1–10, same as `q1/00_data_and_split.ipynb`): 143 patients, 28 healthy and 115 sick, 12 frames per heartbeat, 1,428 clips.
2. **Encoder:** V-JEPA 2 ViT-L (`facebook/vjepa2-vitl-fpc64-256`), frozen. Each clip is resized to 256 × 256. V-JEPA 2 joins 2 frames into one time step, with 16 × 16 patches per step.
3. **What the model sees and guesses:** the encoder gets **only frames 0–7**, so it can't peek at the answer. The answer is the features of **frames 8–11**, taken from encoding the full 12-frame clip.
4. **Predictor:** V-JEPA 2's own pretrained predictor, fine-tuned on healthy training hearts only. L1 loss, AdamW (learning rate 1e-4, weight decay 0.04), batch 8, up to 10 epochs. Epoch 0 means no extra training.
5. **5 runs with the team's split:** each run trains on 19–20 healthy patients, picks the best epoch on 3 other healthy patients, and tests on the last 5–6. **Sick patients are never used for training or for picking the epoch.**
6. **Surprise score:** the average guessing error per clip. A patient's score is the average over all their slices.
7. **AUC:** how often a sick patient scores higher than a healthy one (0.5 is a coin flip, 1 is perfect). Scores from different runs come from different models, so each healthy patient is only compared with sick scores **from the same run**.
8. **Flagged:** a sick patient who scores above at least 90% of the healthy patients.
9. **95% range:** resample whole patients 2,000 times.

---

## Results

### 1. Training worked on healthy hearts

The healthy validation error fell from about 0.50 to 0.44 (**about 12%**) in all 5 runs. It was lowest at **epoch 4** every time, then slowly rose again.

![Training curves](figures/training_curves.png)

### 2. Which diseases score above healthy

| Disease | Patients | AUC | 95% range | Flagged | Verdict |
|---|---|---|---|---|---|
| Right side problem (RV) | 30 | **0.81** | 0.69–0.91 | 11 of 30 | Scores higher than healthy |
| Enlarged heart (DCM) | 30 | **0.78** | 0.65–0.89 | 9 of 30 | Scores higher than healthy |
| Old heart attack (MINF) | 26 | **0.68** | 0.53–0.83 | 9 of 26 | Scores higher, but only just |
| Thick heart wall (HCM) | 29 | **0.60** | 0.44–0.74 | 6 of 29 | No clear difference from healthy |

- The ranges overlap, so we **can't rank the diseases**. RV at 0.81 isn't shown to be easier than DCM at 0.78.
- AUC covers all cutoffs, while flagging uses one strict cutoff. This is why RV has a high AUC but only 11 of 30 patients are flagged.

![Catch vs miss](figures/catch_vs_miss.png)

**35 of 115 patients are flagged (30%). Most patients are missed in all four groups.**

![Flagged patients](figures/flagged_patients.png)

### 3. Is it really seeing the disease?

I computed the same AUC using simple numbers on their own instead of the model:

| Number used | MINF | DCM | HCM | RV |
|---|---|---|---|---|
| **JEPA score** | **0.68** | **0.78** | **0.60** | **0.81** |
| Pixel motion | 0.48 | 0.31 | 0.61 | 0.68 |
| Frames per beat | 0.52 | 0.37 | 0.53 | 0.29 |
| Slices per heart | 0.57 | **0.76** | **0.67** | 0.67 |

- **For DCM, slice count alone does almost as well as the model** (0.76 vs 0.78). For HCM, it does better (0.67 vs 0.60). So differences in how the scans were made, or in heart size, may explain part of the result.
- A number far from 0.5 in either direction means the groups differ on it. That's a warning, not proof that the model uses it.

![Model vs slice count](figures/model_vs_slice_count.png)

### 4. Extra check: only the 3 middle slices

Every patient counts with exactly 3 slices, so slice count can't play a part. I chose this check **after** seeing the main results, so it's an extra check and section 2 stays the main result.

| Disease | All slices | Middle 3 | Change [95% range] | Flagged (middle 3) |
|---|---|---|---|---|
| RV | 0.81 | 0.73 | −0.08 [−0.17, 0.01] | 37% |
| DCM | 0.78 | 0.73 | −0.05 [−0.15, 0.05] | 30% |
| MINF | 0.68 | 0.66 | −0.02 [−0.09, 0.06] | 27% |
| HCM | 0.60 | 0.55 | −0.04 [−0.12, 0.03] | 14% |

The order stays the same and every AUC falls a little. Every change range includes 0, so the drop isn't clear. This check can't tell whether the outer slices added noise or real disease signs.

![All vs middle slices](figures/all_vs_middle_slices.png)

### 5. AUC changes a lot between runs

Each run has only 5–6 healthy test patients, so one patient can move the AUC a lot.

| Disease | Run 0 | Run 1 | Run 2 | Run 3 | Run 4 |
|---|---|---|---|---|---|
| RV | 0.93 | 0.82 | 0.70 | 0.66 | 0.94 |
| DCM | 0.94 | 0.74 | 0.64 | 0.62 | 0.93 |
| MINF | 0.76 | 0.68 | 0.60 | 0.58 | 0.79 |
| HCM | 0.70 | 0.58 | 0.51 | 0.44 | 0.77 |

![AUC per run](figures/auc_per_run.png)

---

## Limits

- **Only 28 healthy hearts.** The 90% cutoff comes from the same 28 people we compare with, so it isn't a separately tested false-alarm rate.
- **The 95% ranges only resample patients.** They don't include the randomness of retraining, so the real uncertainty is bigger.
- **Scan differences** may explain part of the results, especially for DCM.
- **4 of the 7 dropped patients are MINF.** The crop looks for movement, so it may fail more often on weak hearts.
- **One seed per run.** We didn't repeat training with new seeds.
- **Not directly comparable with Q1 and Q2.** Q3 uses V-JEPA 2 with its own predictor and always guesses the last 4 frames. Q1 and Q2 use V-JEPA 2.1 with a small predictor of their own and move the hidden part along the beat.

---

## How to run (Kaggle)

1. Open `jepa-heart-q3.ipynb` on Kaggle and turn on a **GPU (T4)** and **Internet**.
2. Run Blocks 1–16 in order. Blocks 1–10 download ACDC and build the clips. Block 11 makes the features, and Block 12 trains the 5 predictors and saves the two CSV files in `results/`.
3. Blocks 13–16 only read the saved scores, so they rerun in seconds. Block 15 also saves a results notebook and downloads it in the browser.

---

## References

- **ACDC dataset:** O. Bernard et al., "Deep Learning Techniques for Automatic MRI Cardiac Multi-Structures Segmentation and Diagnosis: Is the Problem Solved?", *IEEE Transactions on Medical Imaging*, 2018. Copy used: https://huggingface.co/datasets/msepulvedagodoy/acdc
- **V-JEPA 2:** M. Assran et al., "V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning", 2025. https://arxiv.org/abs/2506.09985 · Checkpoint used: https://huggingface.co/facebook/vjepa2-vitl-fpc64-256
