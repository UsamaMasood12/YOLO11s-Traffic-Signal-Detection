# 🚦 YOLO11s Traffic Signal Detection

A fine-tuned **YOLOv11s** model for real-time traffic signal detection, trained on a custom dataset of 4,680 annotated images. This project demonstrates the complete MLOps workflow from data preparation to model deployment.

![Training Results](runs/detect/yolo11s_custom_dataset/results.png)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Installation](#installation)
- [Usage](#usage)
  - [Training](#training)
  - [Image Prediction](#image-prediction)
  - [Video Prediction](#video-prediction)
  - [Model Export](#model-export)
- [Training Configuration](#training-configuration)
- [Results](#results)
- [Model Weights](#model-weights)
- [File Descriptions](#file-descriptions)
- [License](#license)

---

## 🎯 Overview

This project fine-tunes the **YOLO11s** (small variant) model for detecting **6 traffic signal classes**:

| Class | Description |
|-------|-------------|
| `green` | Green traffic light |
| `red` | Red traffic light |
| `yellow` | Yellow traffic light |
| `left-green` | Left turn green signal |
| `left-red` | Left turn red signal |
| `left-yellow` | Left turn yellow signal |

The model was trained for **100 epochs** with early stopping patience of 50, achieving high accuracy on traffic signal detection tasks.

---

## ✨ Features

- 🎓 **Fine-tuned YOLO11s** model for traffic signal detection
- 📊 **4,680 annotated images** from Roboflow dataset
- 🎥 **Image and video inference** support
- 📦 **ONNX export** for deployment flexibility
- 📈 **Comprehensive training metrics** and visualizations

---

## 📁 Project Structure

```
Fine-tuned-YOLO11/
├── 📂 data/                              # Dataset directory
│   ├── 📂 train/                         # Training images and labels
│   │   ├── 📂 images/                    # Training images
│   │   └── 📂 labels/                    # YOLO format annotations
│   ├── 📂 valid/                         # Validation images and labels
│   │   ├── 📂 images/                    # Validation images
│   │   └── 📂 labels/                    # YOLO format annotations
│   ├── 📂 test/                          # Test images and labels
│   │   ├── 📂 images/                    # Test images
│   │   └── 📂 labels/                    # YOLO format annotations
│   ├── 📂 video/                         # Test videos for inference
│   ├── 📄 data.yaml                      # Dataset configuration file
│   ├── 📄 README.dataset.txt             # Dataset information
│   └── 📄 README.roboflow.txt            # Roboflow export details
│
├── 📂 model/                             # Pre-trained base models
│   └── 📄 yolo11s.pt                     # YOLO11s base weights
│
├── 📂 runs/                              # Training and inference outputs
│   └── 📂 detect/
│       ├── 📂 yolo11s_custom_dataset/    # Training outputs
│       │   ├── 📂 weights/               # Saved model weights
│       │   │   ├── 📄 best.pt            # Best model (highest mAP)
│       │   │   ├── 📄 last.pt            # Last epoch model
│       │   │   └── 📄 best.onnx          # ONNX exported model
│       │   ├── 📄 results.png            # Training metrics graph
│       │   ├── 📄 confusion_matrix.png   # Confusion matrix
│       │   ├── 📄 BoxPR_curve.png        # Precision-Recall curve
│       │   ├── 📄 BoxF1_curve.png        # F1 curve
│       │   └── 📄 args.yaml              # Training arguments
│       ├── 📂 predict/                   # Image prediction outputs
│       └── 📂 video_predict/             # Video prediction outputs
│
├── 📂 scripts/                           # Python scripts
│   ├── 📄 train_custom_yolo.py           # Model training script
│   ├── 📄 pred_custom_img_yolo.py        # Image inference script
│   ├── 📄 pred_custom_vid_yolo.py        # Video inference script
│   └── 📄 exporting_fine_tuned_yolo.py   # Model export script
│
├── 📄 yolo11n.pt                         # YOLO11n base weights (nano variant)
├── 📄 training_output.txt                # Training logs
├── 📄 .gitignore                         # Git ignore rules
└── 📄 README.md                          # This file
```

---

## 📊 Dataset

| Property | Value |
|----------|-------|
| **Source** | [Roboflow - Traffic Signals Dataset](https://universe.roboflow.com/signal-sense-traffic-signal-detection/traffic-signals-mcmpm) |
| **Total Images** | 4,680 |
| **Training Set** | ~3,266 images |
| **Validation Set** | ~926 images |
| **Test Set** | ~490 images |
| **Image Size** | 416×416 (resized) |
| **Format** | YOLOv11 |
| **License** | CC BY 4.0 |

### Dataset Preprocessing
- Auto-orientation of pixel data (with EXIF-orientation stripping)
- Resize to 416×416 (Stretch)
- No image augmentation applied

> ⚠️ **Important**: Download the dataset in **YOLO format** from Roboflow.

---

## 🔧 Installation

### Prerequisites

- Python 3.8+
- CUDA-compatible GPU (recommended)
- pip

### Setup

```bash
# Clone the repository
git clone https://github.com/UsamaMasood12/YOLO11s-Traffic-Signal-Detection.git
cd YOLO11s-Traffic-Signal-Detection

# Install dependencies
pip install ultralytics

# Verify installation
python -c "from ultralytics import YOLO; print('Ultralytics installed successfully!')"
```

---

## 🚀 Usage

### Training

Train the YOLO11s model on your custom dataset:

```bash
python scripts/train_custom_yolo.py
```

**Script: `scripts/train_custom_yolo.py`**
```python
from ultralytics import YOLO

yolo_11_path = 'model/yolo11s.pt'
dataset_yaml_path = 'data/data.yaml'
model = YOLO(yolo_11_path)
model.train(
    data=dataset_yaml_path,
    epochs=100,
    imgsz=640,
    batch=8,
    patience=50,
    name='yolo11s_custom_dataset',
    workers=0,
    device=0  # Use device='cpu' for CPU
)
```

### Image Prediction

Run inference on a single image:

```bash
python scripts/pred_custom_img_yolo.py
```

**Script: `scripts/pred_custom_img_yolo.py`**
```python
from ultralytics import YOLO

best_model_path = 'runs/detect/yolo11s_custom_dataset/weights/best.pt'
test_image_path = 'data/test/images/your_image.jpg'

model = YOLO(best_model_path)
model.predict(
    source=test_image_path,
    show=True,
    save=True,
    conf=0.6,
    device=0
)
```

### Video Prediction

Run inference on video:

```bash
python scripts/pred_custom_vid_yolo.py
```

**Script: `scripts/pred_custom_vid_yolo.py`**
```python
from ultralytics import YOLO

best_model_path = 'runs/detect/yolo11s_custom_dataset/weights/best.pt'
vid_path = 'data/video/your_video.mp4'

model = YOLO(best_model_path)
model.predict(
    source=vid_path,
    show=True,
    save=True,
    conf=0.7,
    device=0
)
```

### Model Export

Export the trained model to ONNX format for deployment:

```bash
python scripts/exporting_fine_tuned_yolo.py
```

**Script: `scripts/exporting_fine_tuned_yolo.py`**
```python
from ultralytics import YOLO

best_model_path = 'runs/detect/yolo11s_custom_dataset/weights/best.pt'
model = YOLO(best_model_path)

# Export to ONNX
model.export(format='onnx', imgsz=640, device=0)

# Optional: Export to TensorFlow Lite
# model.export(format='tflite', imgsz=640, device=0)
```

---

## ⚙️ Training Configuration

| Parameter | Value | Description |
|-----------|-------|-------------|
| `epochs` | 100 | Maximum training epochs |
| `imgsz` | 640 | Input image size |
| `batch` | 8 | Batch size per iteration |
| `patience` | 50 | Early stopping patience |
| `device` | 0 (GPU) | Training device |
| `workers` | 0 | Data loading workers |

---

## 📈 Results

### Training Metrics

![Training Results](runs/detect/yolo11s_custom_dataset/results.png)

### Confusion Matrix

![Confusion Matrix](runs/detect/yolo11s_custom_dataset/confusion_matrix.png)

### Precision-Recall Curve

![Box PR Curve](runs/detect/yolo11s_custom_dataset/BoxPR_curve.png)

### Image Prediction Sample

![Image Prediction](runs/detect/predict/20221120_165722_jpg.rf.730d6ef7f112828c75e429b714c633ff.jpg)

### Video Prediction Sample

![Video Prediction](runs/detect/video_predict/TrafficlightssequencetheorytestUKpart1-ezgif.com-optimize.gif)

---

## 💾 Model Weights

| Model | Path | Description |
|-------|------|-------------|
| **best.pt** | `runs/detect/yolo11s_custom_dataset/weights/best.pt` | Best performing model (highest mAP) |
| **last.pt** | `runs/detect/yolo11s_custom_dataset/weights/last.pt` | Last epoch checkpoint |
| **best.onnx** | `runs/detect/yolo11s_custom_dataset/weights/best.onnx` | ONNX exported model |

### Model Visualization

To visualize the model architecture, upload your `*.pt` or `*.onnx` file to [Netron](https://netron.app/).

---

## 📄 File Descriptions

### Scripts

| File | Description |
|------|-------------|
| `scripts/train_custom_yolo.py` | Trains YOLO11s model on custom traffic signal dataset with configurable hyperparameters |
| `scripts/pred_custom_img_yolo.py` | Runs inference on single images with visualization and saving options |
| `scripts/pred_custom_vid_yolo.py` | Runs inference on video files with real-time detection |
| `scripts/exporting_fine_tuned_yolo.py` | Exports trained model to ONNX format for deployment |

### Configuration Files

| File | Description |
|------|-------------|
| `data/data.yaml` | Dataset paths and class definitions (6 classes) |
| `runs/detect/yolo11s_custom_dataset/args.yaml` | Training configuration and hyperparameters |
| `.gitignore` | Specifies files excluded from version control |

### Output Files

| File | Description |
|------|-------------|
| `training_output.txt` | Complete training logs and metrics |
| `runs/detect/yolo11s_custom_dataset/results.csv` | Epoch-wise training metrics |
| `runs/detect/yolo11s_custom_dataset/results.png` | Training metrics visualization |

---

## 🔗 Resources

- [YOLO11 Training on Custom Data (Video Tutorial)](https://www.youtube.com/watch?v=A1V8yYlGEkI&t=1006s)
- [Ultralytics Documentation](https://docs.ultralytics.com/)
- [Roboflow Traffic Signals Dataset](https://universe.roboflow.com/signal-sense-traffic-signal-detection/traffic-signals-mcmpm)
- [Netron - Model Visualization](https://netron.app/)

---

## 📜 License

This project uses a dataset licensed under **CC BY 4.0**.

---

## 👤 Author

**Usama Masood**

---

<p align="center">
  <i>Built with ❤️ using YOLOv11 and Ultralytics</i>
</p>
