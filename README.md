<div align="center">
  <img src="app/Logo.png" alt="Signature Verifier Logo" width="110" />
  <h1>Signature Verifier</h1>
  <p><strong>Instant, Offline Handwritten Signature Verification on Mobile &amp; Desktop</strong></p>

  <p>
    <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
    <img src="https://img.shields.io/badge/Android%20%26%20Desktop-Kivy-222222?style=for-the-badge&logo=android&logoColor=3DDC84" alt="Android & Desktop" />
    <img src="https://img.shields.io/badge/100%25%20Offline-On--Device%20AI-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="Offline On-Device AI" />
    <img src="https://img.shields.io/badge/License-MIT-2EA043?style=for-the-badge" alt="MIT License" />
  </p>
</div>

---

## Part 1: Overview & Mobile App

### What Is Signature Verifier?

**Signature Verifier** is a mobile and desktop app that checks whether a handwritten signature is **real (genuine)** or **fake (forged)** in seconds — completely **offline**, with no internet connection or cloud upload required.

Simply provide **3 real examples** of a person's signature, then snap a photo, upload an image, or draw a new signature to check. The app compares it against the 3 examples and gives a clear **Match Score** and verdict (`SIMILAR` vs. `DIFFERENT`).

---

### The Problem & The Solution

- **The Problem**: Professionals in banking, legal offices, HR, and document verification spend significant time manually comparing handwritten signatures by eye. Human inspection is slow, tiring, inconsistent across reviewers, and easy to fool with skilled forgeries.
- **The Solution**: **Signature Verifier** speeds up the verification process from minutes to seconds. By learning the subtle writing patterns across 3 reference signatures, the app acts as an instant, private, on-device second pair of eyes — helping reviewers flag suspicious signatures immediately and focus their attention where it matters most.

---

### Mobile App Showcase

<table>
  <tr>
    <td align="center" width="33%">
      <img src="assets/Visual%20match%20of%203%20signatures.jpg" alt="3-Reference Consistency Check" width="260" />
      <br />
      <strong>1. Reference Check</strong><br />
      <sub>Checks that all 3 saved reference signatures actually match each other (<code>83%–90% KEEP</code>).</sub>
    </td>
    <td align="center" width="33%">
      <img src="assets/Original%20test%20match.jpg" alt="Genuine Signature Verified" width="260" />
      <br />
      <strong>2. Genuine Signature</strong><br />
      <sub>Confirms a real signature matches the reference bank: <code>87.5% SIMILAR</code>.</sub>
    </td>
    <td align="center" width="33%">
      <img src="assets/Forged%20test%20match.jpg" alt="Forged Signature Rejected" width="260" />
      <br />
      <strong>3. Forged Signature</strong><br />
      <sub>Flags a forged signature immediately: <code>14.7% DIFFERENT</code>.</sub>
    </td>
  </tr>
</table>

### Key App Features
- **3 Ways to Add a Signature**: Take a photo with your **Camera**, pick an image from your **Gallery**, or sign directly on the **Landscape Drawing Pad**.
- **Built-In Crop Tool**: Easily frame a signature photographed on paper before checking it.
- **Reference Quality Check (`Compare Refs`)**: Verifies that your 3 reference signatures are consistent with each other (`KEEP` vs. `REPLACE`) so a bad sample doesn't throw off results.
- **Instant Verification (`Verify Match`)**: Gives an immediate percentage match and visual pass/fail indicator right on your device.
- **Private & Offline**: Every check runs locally on your phone or computer — no signature images ever leave your device.

---

### Try It Yourself

#### Android App (APK)
Download the pre-built Android app (`sigverifier-0.1-arm64-v8a_armeabi-v7a-debug.apk`) from the **[GitHub Releases](../../releases)** page and install it on any Android 7.0+ (API 24+) device.

#### Desktop App (Windows / Linux / macOS)
```bash
git clone https://github.com/Omar-astro/handwritten-signature-verification.git
cd handwritten-signature-verification
pip install -r requirements.txt
python app/main.py
```

#### Quick Terminal Check (CLI)
Test verification right from the command line using the included sample signatures in `samples/`:
```bash
# Verify a genuine (ID1-G4) and forged (ID1-F1) signature against 3 references
python verify.py \
  --refs samples/ID1-G1.png samples/ID1-G2.png samples/ID1-G3.png \
  --query samples/ID1-G4.png samples/ID1-F1.png

# Check consistency across 3 reference signatures
python verify.py \
  --refs samples/ID1-G1.png samples/ID1-G2.png samples/ID1-F1.png \
  --check-refs
```

---

## Part 2: Results & Datasets Summary

### Model Performance (Tested on 57 Unseen Writers)

To measure real-world reliability, the model was tested exclusively on **57 people it had never seen during training** (`2,593` test signatures), using a fixed cutoff threshold chosen strictly on a separate validation set.

| Verification Mode | ROC-AUC | Accuracy | False Acceptance Rate (FAR) | False Rejection Rate (FRR) | Equal Error Rate (EER) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Single Reference (1-vs-1)** | 0.9214 | 83.61% | 17.23% | 15.54% | 16.30% |
| **3-Signature Bank (App Default)** | **0.9438** | **87.11%** | **13.50%** | **12.04%** | **12.77%** |

> Using a **3-signature reference bank** instead of a single reference improves accuracy by **+3.5%** and reduces Equal Error Rate by **3.53%** across unseen writers.

#### Breakdown by Signature Dataset (3-Signature Bank)

| Dataset | Script / Origin | Test ROC-AUC | Test Accuracy | Reference EER |
| :--- | :--- | :---: | :---: | :---: |
| **BHSig260-Bengali** | Bengali | **0.9836** | **94.66%** | **5.69%** |
| **sign_data** | Multi-writer | **0.9774** | **93.09%** | **8.11%** |
| **BHSig260-Hindi** | Devanagari (Hindi) | 0.9258 | 83.48% | 16.10% |
| **CEDAR** | English | 0.8963 | 81.11% | 17.78% |

<p align="center">
  <img src="assets/evaluation_summary.png" alt="Test ROC Curve, Distance Distribution, and Per-Dataset Breakdown" width="100%" />
</p>

---

### Datasets Used

The model was trained and evaluated across **4 public multi-script signature datasets** totaling **17,303 unique images** (`8,021` genuine, `9,282` forged) from **379 writers**:

| Dataset | Source | Script / Domain | Train Users | Val Users | Test Users |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **BHSig260-Bengali** | [Kaggle](https://www.kaggle.com/datasets/ishanikathuria/handwritten-signature-datasets) | Bengali | 70 | 15 | 15 |
| **BHSig260-Hindi** | [Kaggle](https://www.kaggle.com/datasets/ishanikathuria/handwritten-signature-datasets) | Devanagari (Hindi) | 112 | 24 | 24 |
| **CEDAR** | [Kaggle](https://www.kaggle.com/datasets/ishanikathuria/handwritten-signature-datasets) | English | 39 | 8 | 8 |
| **sign_data (`train`)** | [Kaggle](https://www.kaggle.com/datasets/robinreni/signature-verification-dataset?resource=download) | Multi-writer | 44 | 10 | 10 |
| **Total** | — | **4 Corpora** | **265** *(12,150 imgs)* | **57** *(2,560 imgs)* | **57** *(2,593 imgs)* |

Raw datasets (~4.3 GB) are excluded from Git via `.gitignore`. To reproduce training in [`notebooks/Model.ipynb`](notebooks/Model.ipynb), download the two Kaggle bundles above and place them inside a `Data/` folder at the repository root.

---

### Project Structure

```text
handwritten-signature-verification/
├── app/
│   ├── main.py                         # Kivy / Buildozer application entry point
│   ├── MobileApp.py                    # Cross-platform UI & TFLite verification engine
│   ├── buildozer.spec                  # Android APK build specification
│   └── Logo.png                        # App icon & splash logo
├── assets/                             # App screenshots & evaluation figures
├── models/
│   ├── signature_backbone.tflite       # Exported TFLite inference model (27.2 MB)
│   └── signature_backbone.weights.h5   # Stage-2 DenseNet121 backbone weights (28.4 MB)
├── notebooks/
│   └── Model.ipynb                     # End-to-end data, training, evaluation & export notebook
├── samples/                            # Sample genuine & forged signatures for quick testing
├── verify.py                           # Standalone CLI verification script
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Part 3: Technical Deep Dive

### 1. Data Hygiene & Leakage Prevention
- **Exact MD5 Deduplication**: Hashing every image file before splitting identified and removed **1,026 exact duplicates** (`994` in BHSig260-Bengali, `32` in BHSig260-Hindi), leaving **17,303 unique images**.
- **Duplicate Test-Set Exclusion**: `sign_data/test` (`500` files) was excluded because its writers overlap with `sign_data/train` users `049..069`.
- **Stratified User-Disjoint Split**: Writers are split per dataset (`70% Train / 15% Val / 15% Test`, `seed=42`) with explicit set-disjointness assertions guaranteeing **zero writer leakage** across Train, Validation, and Test splits.

---

### 2. Stroke-Preserving Preprocessing & Augmentation

Every image passes through an identical, deterministic OpenCV pipeline across training (`notebooks/Model.ipynb`), CLI (`verify.py`), and mobile inference (`app/MobileApp.py`):

1. **Alpha Compositing & Grayscale**: RGBA images are composited onto white (`255`); images with `max(H, W) > 1000` are downscaled via `INTER_AREA`.
2. **Illumination Normalization**: Dividing by a `51 × 51` Gaussian-blurred background field removes uneven lighting and shadows.
3. **Stroke-Preserving Otsu Segmentation**: Otsu thresholding sets background pixels to pure white (`255`) while **preserving normalized stroke gray levels/pressure** inside foreground ink regions — retaining pen-pressure cues that hard binary thresholding destroys.
4. **Connected-Components Tight Cropping**: Connected ink components with `area >= 15 px` define a tight bounding box (`10 px` padding) to filter scanner/camera noise specks.
5. **Aspect-Preserving Resize & Scaling**: Signatures are resized to fit inside `128 × 384` (`16 px` margin), centered on white padding, converted to 3-channel RGB, and normalized to `[-1.0, 1.0]`.

During training only, mild geometric augmentations (`RandomRotation(0.01)`, `RandomTranslation(0.10, 0.10)`, `RandomZoom(0.15)`) improve tolerance to natural signing variations.

---

### 3. Siamese DenseNet121 Architecture & Contrastive Loss

- **Shared Backbone**: ImageNet-pretrained `DenseNet121` (`include_top=False`, input `128 × 384 × 3`) with standard ImageNet channel normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
- **Projection Head**: `GlobalAveragePooling2D` → `LayerNormalization` → `Dropout(0.5)` → `Dense(128, kernel_regularizer=L2(1e-3))` → `UnitNormalization` (`||e||_2 = 1`).
- **Similarity Metric & Loss**: Euclidean distance `d(e_a, e_b) = ||e_a - e_b||_2` optimized with **Contrastive Loss** (`margin m = 1.0`):

```text
L(y, d) = y * d^2 + (1 - y) * max(m - d, 0)^2
```

---

### 4. Two-Stage Transfer Learning & Fine-Tuning

Training uses balanced genuine-genuine and genuine-forged pair generation across two controlled stages with `EarlyStopping` and `ReduceLROnPlateau`:
1. **Stage 1 (Frozen Warm-Up)**: All `DenseNet121` layers remain frozen while the projection head adapts to signature embeddings.
2. **Stage 2 (Partial Fine-Tuning)**: The **top 35 layers** of `DenseNet121` are unfrozen (with `BatchNormalization` layers kept frozen for stable statistics) and fine-tuned using `AdamW`.

<p align="center">
  <img src="assets/training_curves.png" alt="Stage 2 Fine-Tuning Loss and Distance Accuracy" width="90%" />
</p>

---

### 5. Inference Scoring, Consistency Check & TFLite Deployment

- **3-Signature Prototype Scoring**: Embeddings of 3 enrolled reference signatures `{r_1, r_2, r_3}` are averaged and L2-normalized into a writer prototype `p = mean(e_r) / ||mean(e_r)||_2`. The Euclidean distance `d = ||e_q - p||_2` to a query embedding `e_q` is converted to a calibrated match score via a logistic mapping (`k = 8.0`, threshold `0.4347`, genuine cutoff `>= 70%`).
- **Credibility-Weighted Consistency Check**: Computes the `3 × 3` pairwise distance matrix among enrolled references (`1-vs-1` threshold `0.4982`) and weights each signature's compatibility by the squared credibility of the other two references to flag outliers (`KEEP` vs. `REPLACE`).
- **TFLite Export & Numerical Parity**: An augmentation-free inference graph exported to `models/signature_backbone.tflite` (**27.2 MB**) was verified on real signature images against the Keras `backbone_model`, achieving **`mean abs diff = 2.24 × 10⁻⁴`** (max `1.29 × 10⁻³`).
- **Building the Android APK from Source (Linux / WSL)**:
  ```bash
  cp models/signature_backbone.tflite app/signature_backbone.tflite
  cd app
  buildozer android debug
  ```

---

## Author & License

Created by **Omar Ashraf**. Released under the [MIT License](LICENSE).
