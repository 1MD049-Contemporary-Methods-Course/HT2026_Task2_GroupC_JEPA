# Q1: When in the heartbeat does sickness show?

**Owner:** Chidinma Deborah Ezeoke

**Short answer:** JEPA notices sick hearts best while the heart **relaxes and fills**, and worst at the **switch from squeezing to relaxing** (frames 2–5).

This folder also has the **shared data notebook**. It downloads ACDC, crops the heart and makes the 5-fold split that all three questions use.

| File | What it does |
|---|---|
| `00_data_and_split.ipynb` | Download ACDC, pick 12 frames per beat, crop the heart, drop 7 bad crops, 5-fold split, save the clips |
| `01_q1_when_in_the_heartbeat.ipynb` | JEPA features, train the predictor on healthy hearts, measure surprise along the beat, AUROC, figures and videos |
| `figures/` | The main pictures from both notebooks |

---

## Everything happens in feature space

Pixels are only used once: as input to the frozen JEPA encoder. After that, every guess, error and score is computed on **JEPA's features**, never on pixels.

```mermaid
flowchart LR
    A["MRI clip<br/>12 frames, 224 × 224"] --> B["Frozen V-JEPA 2.1 encoder"]
    B --> C["Features<br/>6 time steps × 14 × 14 patches<br/>× 1024 numbers"]
    C --> D["Hide 2 time steps"]
    D --> E["Predictor<br/>trained on healthy hearts only"]
    E --> F["Guessed features"]
    C --> G["Real features"]
    F --> H["Surprise = L1 error<br/>between guessed and real features"]
    G --> H
```

- **The predictor never draws pixels.** It guesses the 1,024 feature numbers for each hidden patch.
- **Surprise** is the L1 error between the guessed and the real features, for every patch of the 14 × 14 grid.
- **The glow pictures** show that patch error. Each glowing square is one JEPA patch (16 × 16 pixels of the input), placed back on the scan only so you can see where it is.

This is what JEPA "sees". Each coloured square is one patch, and similar colours mean similar features:

![JEPA features as PCA colours](figures/jepa_features_pca.png)

---

## Data (`00_data_and_split.ipynb`)

- **Dataset:** ACDC cine heart MRI, from a public Hugging Face copy. 150 patients, 5 groups of 30:

  | Group | Meaning |
  |---|---|
  | NOR | Healthy |
  | MINF | Old heart attack |
  | DCM | Enlarged heart |
  | HCM | Thick heart wall |
  | RV | Right side problem |

- **Scans:** short-axis view, 6–21 slices per heart. Each slice has one heartbeat with 12–35 frames.
- **12 frames per beat:** I picked 12 frames spread evenly from the start to the end of each beat, so every clip is one full heartbeat with the same length.
- **Heart crop:** I found the heart automatically, as the part of the image that moves most during the beat. Then I cut a 150 mm square around it and saved it at 128 × 128.
- **Dropped 7 patients** where the automatic crop missed the heart. That leaves **143 patients: 28 healthy, 115 sick**, and 1,428 clips (one per slice).
- **5-fold split on healthy hearts only:** each round trains on 19–20 healthy patients, checks on 3 and tests on 5–6. Every healthy patient is tested exactly once. Sick patients are never used for training.

![Heart crop](figures/data_heart_crop.png)

---

## Method (`01_q1_when_in_the_heartbeat.ipynb`)

1. **Encoder:** V-JEPA 2.1 ViT-L, frozen. Each clip is resized from 128 to 224 pixels and encoded once. The output is 6 time steps × 14 × 14 patches × 1,024 numbers.
2. **Predictor:** a small transformer I trained myself (4 layers, width 256). Hidden patches are replaced by a mask token, and every patch gets a time and a space position.
3. **Training task:** hide 2 of the 6 time steps (4 frames) and guess their features from the other 4. Training uses healthy hearts only, with the L1 loss on the hidden patches. Settings: AdamW, learning rate 0.001 with 5 warm-up epochs, then cosine decay, 150 epochs, keeping the best epoch on the check set. One predictor per fold.
4. **Testing along the beat:** slide the hidden window over 5 positions: frames 0–3, 2–5, 4–7, 6–9 and 8–11.
5. **Surprise:** the L1 error per patch between the guessed and the real features.
6. **Corrected surprise:** each patch is compared with healthy hearts at the same spot and moment (a z-score). Healthy patients are compared with the *other* healthy patients only. So 0 means "as surprising as a healthy heart".
7. **Score per patient:** the average over the patient's slices. "Middle slices" leaves out the top and bottom slice. Each patient is scored by a predictor that never trained on them.
8. **AUROC** per disease against the 28 healthy patients: 0.5 is a coin flip and 1 is perfect.

---

## Results

### 1. The predictor learned the healthy heartbeat

| Fold | Error before training | Error after | Dumb guess | Better than dumb guess |
|---|---|---|---|---|
| 0 | 0.764 | 0.369 | 0.438 | 13.7% |
| 1 | 0.760 | 0.371 | 0.433 | 13.5% |
| 2 | 0.762 | 0.358 | 0.435 | 12.1% |
| 3 | 0.763 | 0.381 | 0.428 | 13.0% |
| 4 | 0.760 | 0.376 | 0.435 | 13.4% |

- The error halves in every fold. "Error before" and "error after" are for one middle-slice clip of a check patient per fold, with frames 4–7 hidden. The dumb-guess comparison is over all check clips and all gap positions.
- The **dumb guess** fills the gap with the average of the time steps just before and after it. The predictor beats it by **13.2% ± 0.7** on average. So it doesn't just blend the two sides of the gap; it learned how a heart moves in between.

![Learning curves](figures/learning_curves_5_folds.png)

What the predictor imagined for a hidden moment, next to the real features and the dumb guess:

![Real vs imagined features](figures/real_vs_imagined_features.png)

### 2. Sick hearts stand out least at the switch from squeezing to relaxing

**Raw surprise:** every heart, healthy ones too, is hardest to guess at frames 2–5. That's the switch from squeezing to relaxing (on average the squeeze ends around frame 4.4 of 11), and every heart makes it at a slightly different moment.

![Raw surprise along the beat](figures/raw_surprise_along_beat.png)

**Compared with healthy hearts:** every sick group stands out least at frames 2–5 and most while the heart relaxes.

![Sick hearts timing](figures/sick_hearts_timing.png)

AUROC per part of the beat (corrected surprise, middle slices):

| Disease | 0–3 | **2–5** | 4–7 | 6–9 | 8–11 | Whole beat |
|---|---|---|---|---|---|---|
| Old heart attack (MINF) | 0.78 | **0.74** | 0.80 | 0.80 | 0.81 | 0.80 |
| Enlarged heart (DCM) | 0.82 | **0.75** | 0.83 | 0.86 | 0.83 | 0.83 |
| Thick wall (HCM) | 0.63 | **0.62** | 0.65 | 0.65 | 0.65 | 0.64 |
| Right side problem (RV) | 0.79 | **0.77** | 0.87 | 0.88 | 0.88 | 0.86 |

- All slices, raw surprise and cosine distance give the same pattern (see the notebook and `figures/auroc_tables.png`).
- At the switch, JEPA struggles with every heart, so sick hearts hide in the noise. While relaxing, JEPA is confident about healthy hearts, so sick hearts stand out.

### 3. Where JEPA is surprised

Each coloured square is one JEPA patch where the surprise is above the healthy level. Healthy barely glows; the sick hearts glow on the heart.

![Surprise per patch](figures/surprise_per_patch.png)

---

## Limits

- Only 28 healthy hearts, all from one hospital.
- The automatic crop failed on 7 patients, who were left out.
- Single hearts are noisy. The timing pattern shows up clearly only when averaging many patients.
- I also checked one fold for a leak, by removing the hidden part *before* the encoder sees the video. The errors, timing and AUROC came out almost the same. This check is not in the notebook.

---

## How to run (Kaggle)

1. Run `00_data_and_split.ipynb` with **Internet on**. It saves `acdc_clips/` (the clip files, `acdc_clips.csv` and `acdc_patients.csv`).
2. In `01_q1_when_in_the_heartbeat.ipynb`, add the first notebook as input: **Add Input → Notebooks → your data notebook**.
3. Turn on a **GPU (T4)** and **Internet**, then run all. Features take about 2–3 minutes, and training the 5 predictors about 18 minutes.

---

## References

- **ACDC dataset:** O. Bernard et al., "Deep Learning Techniques for Automatic MRI Cardiac Multi-Structures Segmentation and Diagnosis: Is the Problem Solved?", *IEEE Transactions on Medical Imaging*, 2018. Copy used: https://huggingface.co/datasets/msepulvedagodoy/acdc
- **V-JEPA 2.1:** L. Mur-Labadia et al., "V-JEPA 2.1: Unlocking Dense Features in Video Self-Supervised Learning", 2026. https://arxiv.org/abs/2603.14482
- **V-JEPA 2:** M. Assran et al., "V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning", 2025. https://arxiv.org/abs/2506.09985
- **Code:** https://github.com/facebookresearch/vjepa2 · Checkpoint used: https://huggingface.co/apiantonio/vjepa2.1-vit-large-384
