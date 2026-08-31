# Fusion Object Detection with CLIP Guidance & Refinement Network

This project implements an advanced object detection pipeline that fuses **DETR (Deformable DETR)** and **YOLOv8** detections, applies **CLIP-based semantic guidance**, extracts rich features, and refines confidence scores using a neural network. The pipeline is designed for high-quality detection, especially in challenging scenarios with small, occluded, or crowded objects.

<p align="center">
  <img src="test_images/image/2.png" width="700">
</p>

## 📁 Project Structure

```text
code/
├── models/
│   ├── clip_guidance.py          # CLIP-based semantic similarity & difficulty scoring
│   ├── detr_detector.py          # Deformable DETR detector
│   ├── yolo_detector.py          # YOLOv8 detector with COCO91 mapping
│   ├── proposal_fusion.py        # Fuses DETR + YOLO proposals (Weighted Box Fusion)
│   ├── hard_region_selector.py   # Provides IoU calculation used by NMS
│   ├── feature_extractor.py      # Constructs 17-dim feature vectors per detection
│   └── refinement_network.py     # Neural network for confidence calibration
├── data/
│   └── training_data.json        # Generated training samples (features + labels)
├── trained_models/
│   ├── refiner_best.pth          # Trained refinement network weights
│   └── refiner_stats.json        # Normalization stats & training history
├── collect_training_data.py      # Script to generate training data from COCO
├── train_refiner.py              # Train the refinement network
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## 🚀 Pipeline Overview

1. **DETR** runs on the full image and produces initial detections.

2. **YOLO** runs on the full image and produces additional detections.

3. **Proposal Fusion** combines overlapping detections from different sources (**DETR + YOLO**) using **Weighted Box Fusion (WBF)**. Only cross-source fusions are allowed; DETR + DETR and YOLO + YOLO fusions are not performed to avoid chain merging.

4. **CLIP Guidance** optionally evaluates semantic similarity and detection difficulty for each detection.

5. **Feature Extraction** builds a **17-dimensional feature vector** for each fused detection, including:

   * Confidence scores
   * Source flags
   * Bounding-box properties such as size, aspect ratio, and position
   * IoU with other detections
   * Overlap count
   * Class support
   * Hardness score
   * CLIP similarity and difficulty
   * Number of fused sources

6. **Refinement Network** takes the feature vector and outputs a calibrated confidence score in the range **[0, 1]**.

7. Final detections are thresholded and **class-wise NMS** is applied.

## 🔧 Installation

### 1. Clone or Download the Repository

Clone the repository or download the source code.

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

> **Note:** On Windows, you may need `pycocotools-windows` instead of `pycocotools`.

For GPU acceleration, install a compatible version of **PyTorch with CUDA** from the official PyTorch website before running the project.

## 📊 Data Preparation

To generate training data for the refinement network, you need the **COCO 2017 dataset**.

### Required Files

Download:

* `train2017` images
* `instances_train2017.json` annotations

### Configure Dataset Paths

Update the dataset paths in:

```text
collect_training_data.py
```

Specifically, check the path configuration around **lines 39–44** and update them to match your local COCO directory structure.

### Generate Training Data

Run:

```bash
python collect_training_data.py
```

This will generate:

```text
data/training_data.json
```

containing the extracted features and corresponding labels.

## 🧠 Training the Refinement Network

Once the training data has been generated, train the refinement network using:

```bash
python train_refiner.py
```

The training script will:

* Split the data by image ID to avoid data leakage.
* Normalize features when enabled.
* Use weighted sampling to handle class imbalance and small-object cases.
* Save the best model and training statistics to `trained_models/`.

The resulting files include:

```text
trained_models/
├── refiner_best.pth
└── refiner_stats.json
```

## 🔍 Running Inference

The main inference pipeline can be used through `FusionDetector` from:

```text
models/fusion_detector.py
```

Example:

```python
from models.fusion_detector import FusionDetector
from PIL import Image

detector = FusionDetector(
    detr_model_name="SenseTime/deformable-detr",
    yolo_model_name="yolov8l.pt",
    refinement_weights="trained_models/refiner_best.pth",
    device="cuda",
)

image = Image.open("test.jpg")

results = detector.detect(image)

for det in results:
    print(det["class"], det["confidence"], det["bbox"])
```

## ⚙️ Configuration Tips

### Paths

Update all dataset and model path variables in:

```text
collect_training_data.py
train_refiner.py
```

to match your local environment.

### Detection Thresholds

You can adjust the following parameters according to your use case:

```text
DETR_CONFIDENCE_THRESHOLD
YOLO_CONFIDENCE_THRESHOLD
decision_threshold
```

The `decision_threshold` is used by `FusionDetector` to determine which refined detections are retained.

### CLIP Guidance

CLIP-based guidance can be disabled when semantic guidance is not required:

```python
use_clip_guidance=False
```

Disabling CLIP can reduce memory usage and inference time.

## 📝 Dependencies

The project uses the following main dependencies:

* **PyTorch**
* **Torchvision**
* **Transformers** (Hugging Face)
* **Ultralytics** (YOLO)
* **OpenAI CLIP**
* **pycocotools**
* **Pillow**
* **tqdm**
* **NumPy**

All required packages are listed in:

```text
requirements.txt
```

## 🤝 Contributing

Contributions, issues, and pull requests are welcome.

For major changes, please open an issue first to discuss the proposed modification.

## 📄 License

This project is provided for research and educational purposes.

Use at your own discretion.

## ⚠️ Status of `hard_region_selector.py`

In the current version of the project, the `hard_region_selector.py` module **is not used as an independent component**.

Its only role is to provide the `calculate_iou` function used for performing **Non-Maximum Suppression (NMS)** inside the `fusion_detector.py` module.

The main methods of this class, `select_regions` and `select`, are not called by the main pipeline and therefore have no impact on the final detection output.

### Recommendation

If you plan to add hard-region extraction and analysis capabilities in the future, keeping this file may be useful.

Otherwise, to reduce complexity and unnecessary dependencies, you can:

* Remove the related imports.
* Move the `calculate_iou` function directly into the `FusionDetector` class.
* Completely delete the `hard_region_selector.py` file from the project.

These changes will not affect the current system's functionality.

⚠️ Important Configuration Note

For generating higher-quality detections and improving the training of the MLP refinement network, the YOLO detector is configured with a confidence threshold of:

confidence_threshold=0.25

This relatively low threshold is used during training-data generation to retain a larger set of candidate detections, providing more diverse samples for training the MLP refinement network.

Depending on your experimental setup, you can adjust this value to match the YOLO confidence threshold used in the baseline experiments reported in the paper.

---

## 📊 Results

### Table 1: Average Precision (AP) Comparison

| Model                   |        AP |      AP₅₀ |      AP₇₅ |       APₛ |       APₘ |   APₗ |
| ----------------------- | --------: | --------: | --------: | --------: | --------: | ----: |
| Deformable DETR         |     0.445 |     0.637 |     0.487 |     0.271 |     0.476 | 0.596 |
| YOLO Full Image         |     0.468 |     0.603 |     0.511 |     0.275 |     0.523 | 0.661 |
| **Detections**          | **0.487** | **0.663** | **0.531** | **0.311** | **0.524** | 0.658 |
| Detections + Conf       |     0.481 |     0.660 |     0.522 |     0.307 |     0.517 | 0.651 |
| Detections + NMS        |     0.473 |     0.645 |     0.514 |     0.301 |     0.506 | 0.644 |

### Table 2: Average Recall (AR) Comparison

| Model                   |        AR |      AR₅₀ |      AR₇₅ |       ARₛ |       ARₘ |       ARₗ |
| ----------------------- | --------: | --------: | --------: | --------: | --------: | --------: |
| Deformable DETR         |     0.352 |     0.588 |     0.629 |     0.419 |     0.673 |     0.817 |
| YOLO Full Image         |     0.358 |     0.526 |     0.533 |     0.309 |     0.590 |     0.735 |
| **Detections**          | **0.368** | **0.590** | **0.645** | **0.437** | **0.695** | **0.823** |
| Detections + Conf       |     0.367 |     0.568 |     0.597 |     0.409 |     0.644 |     0.749 |
| Detections + NMS        | **0.368** |     0.558 |     0.580 |     0.393 |     0.620 |     0.751 |

