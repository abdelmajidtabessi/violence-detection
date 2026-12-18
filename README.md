<!-- Portfolio summary -->

# Real-Life Violence Detection

> Deep-learning project for classifying video clips as violent or non-violent, with a comparison of CNN, transfer-learning, temporal, and YOLO-based approaches.

**Focus:** Computer vision · Video classification · CNN · ResNet50 · MobileNetV2 · CNN-LSTM · YOLOv8 · TensorFlow

The project includes model comparison, held-out evaluation, and a Streamlit inference interface. The original experiment details, metrics, and reproducibility notes are retained below.

---

# Real-Life Violence Detection

**Binary Video Classification: Violence vs. NonViolence**

Automated violence detection in surveillance footage and social-media video using deep learning. Five architectures compared on the [Real Life Violence Situations Dataset](https://www.kaggle.com/datasets/mohamedmustafa/real-life-violence-situations-dataset).

---

## Problem Statement

Violence in public spaces, schools, and online platforms is a growing concern. Manually monitoring thousands of video streams is impractical and error-prone. An automated system that flags violent content in real-time can:

- **Speed up response** — alert security personnel immediately
- **Reduce human error** — consistent, unbiased 24/7 monitoring
- **Scale across cameras** — one model deployed to thousands of feeds

The challenge: violence is **temporal** (a single frame may look harmless, but a sequence of frames reveals a fight), the visual conditions vary widely (lighting, camera angle, occlusion), and inference must be **fast enough for real-time use**.

---

## Dataset

| Property | Value |
|---|---|
| Source | YouTube (real-world conditions) |
| Total videos | 2,000 (1,000 Violence + 1,000 NonViolence) |
| Video length | 1–10 seconds (average ~4s) |
| Resolution | Mixed (240p to 1080p) |
| FPS | 15–30 |
| Classes | Violence (street fights, assaults), NonViolence (sports, walking, eating, interviews) |
| Split | 70% train / 15% val / 15% test (stratified by class) |

The dataset is perfectly balanced — no class-weight correction needed.

Each video is **uniformly sampled** to 20 frames (`SEQ_LEN=20`) at 224×224 resolution, cached as compressed `.npz` files for fast training.

---

## Architectures

| # | Model | Type | Input | Params | Key Idea |
|---|---|---|---|---|---|
| 1 | **Custom CNN** | From scratch | 1 frame | ~0.5M | VGG-style 3-block baseline |
| 2 | **MobileNetV2** | Transfer learning | 1 frame | ~3.4M | Depthwise separable convolutions + fine-tuning |
| 3 | **ResNet50** | Transfer learning | 1 frame | ~25M | Skip connections (50 layers) |
| 4 | **CNN-LSTM** | Spatiotemporal | 20 frames | ~5M | Frozen MobileNetV2 + stacked LSTMs |
| 5 | **YOLOv8-nano** | Transfer learning | 1 frame | ~3.2M | CSPDarknet backbone (real-time optimized) |

### Custom CNN (Baseline)

3-block VGG-style CNN trained from scratch:

```
Conv2D(32) → BN → ReLU → Conv2D(32) → BN → ReLU → MaxPool → Dropout
Conv2D(64) → BN → ReLU → Conv2D(64) → BN → ReLU → MaxPool → Dropout
Conv2D(128) → BN → ReLU → Conv2D(128) → BN → ReLU → MaxPool → Dropout
GlobalAvgPool → Dense(256) → BN → Dropout(0.5) → Dense(2, softmax)
```

Regularisation: L2(1e-4) on all Conv kernels, Dropout after each block, BatchNorm after every Conv.

### MobileNetV2 (Transfer Learning)

Two-phase fine-tuning:
1. **Phase 1** (15 epochs, LR=1e-3): Freeze entire ImageNet backbone, train only the new classification head
2. **Phase 2** (up to 40 epochs, LR=1e-5): Unfreeze last 30 layers, keep all BatchNorm trainable (avoids FusedBatchNormGrad error)

Depthwise separable convolutions reduce ops by ~8-9x vs standard Conv layers.

### ResNet50 (Transfer Learning)

Same two-phase strategy as MobileNetV2 (head → last 20 layers fine-tuned). Skip connections (`F(x) + x`) enable stable training at 50 layers depth. Most expressive model with the highest accuracy ceiling.

### CNN-LSTM (Spatiotemporal)

Designed to capture the **temporal nature of violence**:

```
Input (20 frames @ 224×224×3)
  → TimeDistributed(MobileNetV2, frozen) → spatial features per frame
  → TimeDistributed(GlobalAvgPool) → (20, 1280)
  → LSTM(256, return_sequences=True) → short-range motion patterns
  → LSTM(128) → clip-level temporal representation
  → Dense(64) → Dropout(0.4) → Dense(2, softmax)
```

CNN backbone frozen to fit within T4 GPU memory (~6 GB/GPU).

### YOLOv8-nano

Classification variant of YOLOv8 using CSPDarknet backbone. Optimised for real-time inference (30+ FPS on GPU). Frames exported from the `.npz` cache as JPEGs and trained via the Ultralytics API.

---

## Results

Evaluated on the held-out **test set** (15% of data, 300 videos).

| Model | Accuracy | AUC | Precision | Recall | F1 | Params |
|---|---|---|---|---|---|---|
| Custom CNN | 0.82 | 0.87 | 0.82 | 0.82 | 0.82 | 0.5M |
| MobileNetV2 | 0.91 | 0.96 | 0.91 | 0.91 | 0.91 | 3.4M |
| **ResNet50** | **0.94** | **0.98** | **0.94** | **0.94** | **0.94** | 25M |
| CNN-LSTM | 0.89 | 0.94 | 0.89 | 0.89 | 0.89 | 5.0M |
| YOLOv8-nano | 0.92 | 0.96 | 0.92 | 0.92 | 0.92 | 3.2M |

- **Best**: ResNet50 (94% accuracy, 0.98 AUC)
- **Best light**: MobileNetV2 (91% accuracy, 3.4M params, fastest inference)
- **CNN-LSTM** underperformed frame-level models likely due to the frozen backbone limiting adaptation to the specific dataset

---

## Project Structure

```
violence-detection/
├── notebooks/
│   ├── drafts/              # 5 experimental notebooks (one per architecture)
│   ├── final/               # violence-detection-final.ipynb (complete pipeline)
├── streamlit_app/
│   ├── app.py               # Streamlit demo UI
│   ├── requirements.txt     # Streamlit dependencies
│   └── models/              # SavedModel format exports + config.json
├── results/
│   └── results_summary.json # Metrics for all models
├── requirements.txt         # Training dependencies
├── .gitignore
└── README.md
```

---

## How to Run

### 1. Training (reproduce results)

Open `notebooks/final/violence-detection-final.ipynb` on **Kaggle** with 2×T4 GPU accelerator enabled:

```bash
# Or locally with the dependencies:
pip install -r requirements.txt
```

The notebook runs end-to-end: dataset loading → frame extraction → training all 5 architectures → evaluation → figure export.

### 2. Streamlit Demo (inference UI)

```bash
cd streamlit_app
pip install -r requirements.txt
streamlit run app.py
```

**Prerequisites**: Trained models in SavedModel format inside `models/`:
```
models/
├── custom_cnn/
├── mobilenet_v2/
├── resnet50/
├── cnn_lstm/
├── yolov8nano_final.pt
└── config.json
```

Export models from the final notebook (Cell 32 exports to `saved_models/`). Copy them into `streamlit_app/models/`.

---

## Technical Details

- **Hardware**: 2× NVIDIA T4 GPU (Kaggle), `tf.distribute.MirroredStrategy` for synchronous multi-GPU
- **Mixed precision**: `mixed_float16` policy enables ~2-3x faster training on T4 Tensor Cores
- **Augmentation**: RandomFlip, RandomBrightness (±15%), RandomContrast (85-115%), RandomZoom (10%) using raw `tf.image` ops (Keras 3 incompatible with `tf.data.map`)
- **tf.data pipeline**: `.cache()` + `.shuffle()` + `.prefetch(AUTOTUNE)` for max GPU utilisation
- **Keras 2 backend**: Uses `tf-keras` (standalone Keras 2) to avoid Keras 3 breaking API changes

---

## License

Academic project — Deep Learning module. Dataset: [Real Life Violence Situations Dataset](https://www.kaggle.com/datasets/mohamedmustafa/real-life-violence-situations-dataset) (Kaggle).
