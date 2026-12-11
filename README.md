# Hand Signature Verification (Siamese DenseNet121 + Kivy Mobile App)

An end-to-end **offline handwritten signature verification** system powered by a Siamese **DenseNet121** neural network trained with contrastive loss, paired with a cross-platform **Kivy / Android (TFLite)** mobile application for real-time on-device signature verification.

---

## Features

- **Siamese DenseNet121 Backbone**: Extracts L2-normalized 128-dimensional signature embeddings from `128 × 384` RGB preprocessed signature images.
- **Multi-Dataset Training & User-Disjoint Evaluation**: Trained and evaluated across 4 handwritten signature datasets (**BHSig260-Bengali**, **BHSig260-Hindi**, **CEDAR**, and **sign_data**) with strict user-disjoint splits and exact MD5 deduplication.
- **Stroke-Preserving Preprocessing**: Illumination normalization, Otsu ink-mask segmentation (preserving stroke gray levels/pressure), connected-components tight cropping, and aspect-preserving resize with white padding.
- **3-Signature Enrollment Bank & Consistency Check**: Enrolls 3 reference signatures per user, checks internal enrollment consistency, and verifies queried signatures against the reference bank.
- **On-Device TFLite Mobile & Desktop App**: Built with Kivy (`app/MobileApp.py`), supporting:
  - Camera capture, gallery upload, and freehand landscape drawing pad
  - Interactive cropping tool
  - Real-time on-device TFLite inference (`models/signature_backbone.tflite`, 27.2 MB)
  - Android APK packaging via Buildozer (`app/buildozer.spec`)

---

## Project Structure

```text
Hand Signiture detection/
├── app/
│   ├── main.py                         # Kivy / Buildozer application entry point
│   ├── MobileApp.py                    # Full Kivy UI + TFLite verification engine
│   ├── buildozer.spec                  # Android APK build configuration
│   └── Logo.png                        # Application icon and splash logo
├── models/
│   ├── signature_backbone.tflite       # Exported TFLite inference model (27.2 MB)
│   └── signature_backbone.weights.h5   # Final Stage-2 DenseNet121 backbone weights (28.4 MB)
├── notebooks/
│   └── Model.ipynb                     # Data pipeline, 2-stage training, evaluation & TFLite export
├── samples/
│   ├── ID1-G1.png ... ID1-F1.png       # Sample genuine & forged signatures (Writer 1)
│   └── ID2-G1.jpg ... ID2-F1.jpg       # Sample genuine & forged signatures (Writer 2)
├── requirements.txt                    # Python dependencies
├── .gitignore
└── README.md
```

---

## Model Architecture & Performance

### Architecture
- **Base Encoder**: Pretrained `DenseNet121` (`include_top=False`, input `128 × 384 × 3`) with ImageNet normalization
- **Embedding Head**: `GlobalAveragePooling2D` → `LayerNormalization` → `Dropout(0.5)` → `Dense(128, L2=1e-3)` → `UnitNormalization` (L2-normalized 128-D embedding)
- **Similarity Metric & Loss**: Euclidean distance with Contrastive Loss (`margin = 1.0`)
- **Two-Stage Training**:
  1. **Stage 1**: Frozen DenseNet121 backbone warm-up
  2. **Stage 2**: Fine-tuning upper DenseNet121 layers with `AdamW`, `ReduceLROnPlateau`, and `EarlyStopping`

### Unbiased Test Results (57 Unseen Test Users)

All decision thresholds were selected strictly on the validation split and applied unchanged to the unseen test split.

| Evaluation Mode | ROC-AUC | Accuracy @ Val Thr | FAR | FRR | Reference EER |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1-vs-1 Pair Verification** | 0.9214 | 83.61% | 17.23% | 15.54% | 16.30% |
| **3-Signature Bank (Stage 2 Best)** | **0.9438** | **87.11%** | **13.50%** | **12.04%** | **12.77%** |

#### Per-Dataset Test Breakdown (3-Signature Bank)

| Dataset | Test ROC-AUC | Test Accuracy @ Val Thr | Reference EER |
| :--- | :---: | :---: | :---: |
| **BHSig260-Bengali** | 0.9836 | 94.66% | 5.69% |
| **sign_data** | 0.9774 | 93.09% | 8.11% |
| **BHSig260-Hindi** | 0.9258 | 83.48% | 16.10% |
| **CEDAR** | 0.8963 | 81.11% | 17.78% |

> **TFLite Export Verification**: Verified on real signature images against the Keras `backbone_model` with a mean absolute difference of `2.24e-04` (max `1.29e-03`).

---

## Getting Started

### 1. Clone the Repository & Install Dependencies

```bash
git clone <your-repo-url>
cd "Hand Signiture detection"
pip install -r requirements.txt
```

### 2. Run the Signature Verifier App (Desktop)

The app automatically locates `models/signature_backbone.tflite`:

```bash
python app/main.py
```

You can immediately test the app using the genuine (`*-G*`) and forged (`*-F*`) signature images inside `samples/`.

### 3. Install the Android App (APK)

Download the pre-built Android APK (`sigverifier-0.1-arm64-v8a_armeabi-v7a-debug.apk`) directly from the [GitHub Releases](../../releases) page and install it on an Android device (Android 7.0+ / API 24+).

Alternatively, to build the Android APK yourself (Linux / WSL), copy the TFLite model into `app/` before running Buildozer:

```bash
cp models/signature_backbone.tflite app/signature_backbone.tflite
cd app
buildozer android debug
```

The generated APK will appear in `app/bin/`.

### 4. Dataset & Retraining with the Notebook

The training dataset (`Data/`, ~4.3 GB) is excluded from this repository via `.gitignore`. To retrain or evaluate the model:

1. Download the datasets (**BHSig260-Bengali**, **BHSig260-Hindi**, **CEDAR**, **sign_data**) from: `<dataset-link-placeholder>`
2. Place them inside a `Data/` folder at the repository root.
3. Open and run `notebooks/Model.ipynb` in Jupyter Lab / VS Code.
