# Q2: Does video JEPA actually matter?

**Dan Zhang**



I worked on Question 2 of our group project on cardiac anomaly detection with the ACDC MRI dataset. I wanted to understand how much the choice of visual representation affects the results, and whether the predictor is sensitive to the temporal order of its input features.

I used the group's shared Q1 setup and V-JEPA baseline as my starting point. My work adds the DINOv3 comparison, a feature shuffling experiment, and patient-level evaluation with bootstrap confidence intervals. The accompanying notebook is [`jepa-heart-q2.ipynb`](jepa-heart-q2.ipynb).

This README records the results and conclusions from my presentation. After the presentation, I went back through the code and found a few things I would like to improve. I describe those next steps at the end.

## Data and shared setup

I used 1,428 MRI clips from 143 patients: 28 healthy patients and 115 patients with cardiac abnormalities. Each stored clip contains 12 grayscale frames at 128 × 128 pixels. I resized the frames to 224 × 224 for feature extraction.

I kept the same predictor architecture, five-fold patient splits and training hyperparameters for both encoders. I trained the predictors on healthy patients only. In each fold, I used three healthy patients for validation and held out five or six healthy patients for testing. I used the same fixed assignment of abnormal patients to fold predictors for both encoders.

For evaluation, I excluded the first and last slice of each patient. I averaged the errors across the five masked positions and then across the remaining slices, giving one score per patient. I used this score to distinguish healthy from abnormal patients.

## Experiment 1: replacing V-JEPA with DINOv3

I replaced the frozen V-JEPA 2.1 Large encoder with a frozen DINOv3 ViT-L/16 encoder. I kept the predictor and the training setup the same.

Since DINOv3 processes one image at a time, I fed it the twelve MRI frames individually. I then averaged the patch features from every two neighbouring frames. This gave me the same feature shape as V-JEPA:

```text
6 time steps × 14 × 14 spatial patches × 1,024 feature dimensions
```

I used the same four-layer Transformer predictor to reconstruct two hidden feature time steps from the four visible steps. I also kept the simple neighbour baseline from Q1, which averages the visible features immediately before and after the hidden interval. At the ends of the clip, it uses the one available neighbouring step.

### Anomaly detection results

I evaluated both the trained predictor and the neighbour baseline using the L1 prediction error as the anomaly score.

|Encoder|Method|Patient-level AUROC|95% bootstrap confidence interval|
|-|-|-:|-|
|V-JEPA 2.1|Trained predictor|**0.7829**|0.6720 to 0.8742|
|V-JEPA 2.1|Neighbour averaging|0.6025|0.4885 to 0.7180|
|DINOv3|Trained predictor|**0.5429**|0.4339 to 0.6528|
|DINOv3|Neighbour averaging|0.4388|0.3276 to 0.5522|

I used 5,000 bootstrap samples, resampling healthy and abnormal patients separately. I used the same resampled patients for all methods so that the comparisons were paired.

V-JEPA achieved an AUROC of about **0.78**, while DINOv3 dropped to about **0.54**, which is close to random. The paired AUROC difference was **0.2401**, with a 95% confidence interval of **0.1074 to 0.3693**. The interval did not include zero.

### Reconstruction error and anomaly detection

What surprised me was the difference in reconstruction performance. In the saved validation results, the V-JEPA predictor reduced the reconstruction error by about **13%** compared with neighbour averaging. With DINOv3, the predictor was worse than simple averaging: its mean validation L1 error was about **0.3979**, compared with **0.3205** for the neighbour baseline.

This also suggests that lower reconstruction error does not necessarily mean better anomaly detection. With DINOv3, neighbour averaging had the lower error on healthy validation clips, but the trained predictor had the higher anomaly detection AUROC.

I understand these as two different questions. Reconstruction error measures how closely the model predicts the features. AUROC measures how well the resulting scores separate healthy and abnormal patients. A method can reconstruct both groups quite well without producing a useful difference between them.

These results suggest that the type of visual representation matters in this experiment. However, the two encoders differ in more than video versus single images: they were pretrained on different data with different objectives. In addition, the V-JEPA checkpoint was trained at 384 × 384 pixels (`vit-large-384`), while I ran it at 224 × 224. This comparison therefore cannot attribute the difference to temporal information alone.

## Experiment 2: shuffling the visible feature steps

For the second experiment, I wanted to see whether the predictor uses the temporal order of the features.

I shuffled the four visible feature time steps, kept the two hidden targets unchanged, and repeated this five times. I used the same permutations for V-JEPA and DINOv3.

|Encoder|Original AUROC|Mean AUROC after shuffling|
|-|-:|-:|
|V-JEPA 2.1|0.7829|0.7829|
|DINOv3|0.5429|0.5425|

Almost nothing changed. Both models kept almost exactly the same AUROC.

One possible explanation is that V-JEPA had already captured temporal information during feature extraction. Another possibility is that the predictor relies more on spatial information. Since I shuffled the extracted features rather than the original MRI frames, I cannot fully separate these two explanations with this experiment.

The error bars in the shuffling figure show the standard deviation across the five permutations. I also calculated patient-bootstrap confidence intervals for the change in AUROC in the notebook.

## What I concluded in the presentation

I found that V-JEPA provided a much stronger anomaly detection signal than DINOv3 in our experiment. The comparison suggests that the choice of visual representation matters for this task.

I also found that lower reconstruction error did not necessarily lead to better anomaly detection. The neighbour comparison helped me see why I needed to look at both metrics.

Shuffling the visible feature steps made very little difference to AUROC. I considered both temporal information already present in the encoder features and the predictor's possible reliance on spatial information as explanations. The experiment did not fully separate them.

These results lead to Q3: which diseases can this signal detect, and which ones does it miss?

## What I noticed after the presentation

After the presentation, I reviewed the notebook again and found several ways to improve the implementation and make it easier for someone else to follow. I have kept the presented results above. I have not yet rerun the changes listed below.

### 1\. Weight the validation loss by batch size

I noticed that my current `evaluate()` function averages the loss of each batch equally. The last batch can contain fewer clips, so those clips receive more weight in the final validation loss.

I would like to change this to weight each batch loss by its number of clips. Since I use validation loss to select checkpoints and decide when to stop training, I plan to rerun predictor training and evaluation after this change. I will also check the reported reconstruction improvement again.

This affects checkpoint selection, early stopping and the reported reconstruction errors. The AUROC scores are computed for each clip separately, so this averaging does not enter them directly, and I expect the main conclusions to hold. I will confirm this when I rerun the notebook.

### 2\. Clean up the experimental notebook

I left some intermediate checks in the notebook, including an early DINOv3 float16 trial that produced NaN values. I later changed the computation to float32 and stored the features as float16 after checking for overflow. The final extracted features passed the finite-value checks.

I would like to keep one clear feature extraction function, remove repeated path searches and debugging output, and separate the shared Q1 setup from my Q2 experiments. I also want to use more specific variable names so that plotting code does not overwrite names used by the encoder.

### 3\. Make repeated runs easier to compare

I used the same predictor architecture and training hyperparameters, but I did not use the same training seed for each encoder and fold. I would like to match the seeds more carefully and record the software and model versions alongside the results.

The current bootstrap intervals describe uncertainty from resampling patients with the trained models fixed. Repeating training with different seeds would help me understand how much the results change between runs.

### 4\. Test temporal information at another point in the pipeline

I extract features from the complete clip before masking or shuffling them. As a follow-up, I would like to compare this with changing the original frame order before feature extraction. This would help me distinguish changes introduced by the video encoder from the predictor's response to the order of already extracted features.

## What I learned

* **I need to distinguish the metrics I am discussing.** Healthy reconstruction loss and healthy-versus-abnormal AUROC answer different questions. I learned to name the metric and evaluation set when saying that one method performs better.
* **A simple baseline can reveal something useful.** Neighbour averaging helped me understand the predictor's behaviour, especially when its reconstruction error and anomaly detection performance moved in different directions.
* **The point where I change the input matters.** Shuffling frames before encoding and shuffling features afterwards test different parts of the pipeline.
* **Small implementation details deserve a second look.** Reviewing the validation loop helped me notice how averaging batches can change the weight given to individual clips. I want to check these details earlier in my next project.

## Running the current notebook

I ran the notebook on Kaggle with a Tesla T4 GPU. To reproduce the current workflow:

1. Attach the shared `jepa-heart` notebook output containing the `acdc\_clips` directory, `acdc\_clips.csv`, `acdc\_patients.csv`, and the patient `.npy` files.
2. Enable a GPU accelerator and Internet access.
3. Add a Kaggle Secret named `HF\_TOKEN` for a Hugging Face account with access to the DINOv3 checkpoint.
4. Run the notebook from the first cell. The Q2 section reuses the features, patient splits, predictor definitions and checkpoints created earlier in the notebook.

The saved output records Transformers version `5.20.2`. The current installation command uses a broader version requirement, which I plan to make more specific when I clean up the notebook.

I save the Q2 result tables and plots under `/kaggle/working/q2/`, including:

* `auroc\_comparison.csv`
* `auroc\_bootstrap\_ci.csv`
* `paired\_auroc\_comparison.csv`
* `shuffling\_results.csv`
* `shuffling\_summary.csv`
* `shuffling\_bootstrap\_ci.csv`
* `roc\_comparison.png`
* `temporal\_shuffling\_ablation.png`

## References

* [Q2 notebook and saved results](jepa-heart-q2.ipynb)
* [V-JEPA 2.1 Large checkpoint used in the notebook, via the apiantonio Hugging Face port](https://huggingface.co/apiantonio/vjepa2.1-vit-large-384)
* [DINOv3 ViT-L/16 checkpoint](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)

