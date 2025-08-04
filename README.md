
# 🧠 Image Classification with EfficientNet, ResNet, and YOLOv8

This project implements and compares multiple image classification models using EfficientNet, ResNet18, and YOLOv8. The models are trained on a custom binary classification dataset (cats vs. dogs) and support inference on new images.

---

## 📁 Project Structure

```
image_classification/
│
├── dataset/                       # Dataset for EfficientNet/ResNet (train/valid split)
│   └── train/
│       ├── cat/
│       └── dog/
│   └── valid/
│       ├── cat/
│       └── dog/
│
├── dataset_yolo/                 # YOLO format dataset
│   ├── dataset/
│   ├── dataset.yaml
│   ├── generate_labels.py
│   └── runs/                     # YOLO training outputs
│
├── models/                       # Saved model weights
│   ├── efficientnet_b0.pth
│   ├── resnet18.pth
│   └── yolov8n.pt
│
├── runs/classify/                # Inference results
│
├── infer.py                      # Unified inference script
├── train_efficientnet.py        # Training EfficientNetB0
├── train_resnet.py              # Training ResNet18
├── train_yolo.py                # Training YOLOv8
├── generate_sample_data.py      # Optional dataset generator
├── sample.jpg                    # Test image
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/image_classification.git
cd image_classification
```

### 2. Create & Activate Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🏋️‍♂️ Training

### EfficientNet

```bash
python train_efficientnet.py
```

### ResNet18

```bash
python train_resnet.py
```

### YOLOv8 (via Ultralytics)

```bash
python train_yolo.py
```

---

## 🧪 Inference

Make predictions on an image (e.g., `sample.jpg`) using:

```bash
python infer.py --model efficientnet --image sample.jpg
python infer.py --model resnet --image sample.jpg
python infer.py --model yolo --image sample.jpg
```

Replace `--model` with one of: `efficientnet`, `resnet`, or `yolo`.

---

## 📦 Requirements

See [`requirements.txt`](./requirements.txt) for a list of required packages.

---

## 🔖 Notes

- YOLOv8 is powered by [Ultralytics](https://github.com/ultralytics/ultralytics).
- Dataset follows standard folder-based format for `torchvision.datasets.ImageFolder`.
- For YOLO, annotations are auto-generated using `generate_labels.py`.

---

## 🧑‍💻 Author

**Guneet Singh Bagga**  
Feel free to fork and improve!
