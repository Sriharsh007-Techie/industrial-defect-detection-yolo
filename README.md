# Industrial Defect Detection using YOLOv8

This project implements an industrial defect classification pipeline using YOLOv8 and PyTorch with GPU acceleration.

The model is trained on a real-world casting product inspection dataset to classify defective and non-defective industrial components.

---

## Project Overview

Industrial quality inspection is an important task in manufacturing systems.  
This project uses a deep learning-based computer vision pipeline to automatically detect casting defects from grayscale industrial images.

The implementation uses:

- YOLOv8 Classification
- PyTorch
- CUDA GPU acceleration
- JupyterLab
- Python 3.11

---

## Dataset

Dataset used:

- Casting Product Image Dataset
- Source: Kaggle

Classes:
- `def_front` → defective casting
- `ok_front` → non-defective casting

---

## Model

Model used:

- `yolov8n-cls.pt`

Why YOLOv8 Nano?
- lightweight
- fast training
- suitable for edge devices
- compatible with GTX 1050 Ti GPU

---

## Training Configuration

| Parameter | Value |
|---|---|
| Epochs | 20 |
| Image Size | 224 |
| Batch Size | 16 |
| Device | NVIDIA GTX 1050 Ti |
| Framework | PyTorch + CUDA |

---

## Results

Final Validation Accuracy:

- Top-1 Accuracy: **100%**
- Top-5 Accuracy: **100%**

Inference Speed:
- ~2 ms per image

---

## Sample Prediction

![Prediction](assets/sample_prediction.png)

---

## Project Structure

```text
industrial_defect_detection_yolo/
│
├── notebooks/
├── src/
├── models/
├── outputs/
├── assets/
├── runs/
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Installation

Clone repository:

```bash
git clone <your_repo_link>
cd industrial_defect_detection_yolo
```

Create virtual environment:

```bash
python -m venv venv
```

Activate environment:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Run Training

Launch JupyterLab:

```bash
jupyter lab
```

Open:

```text
notebooks/yolo_training.ipynb
```

---

## Future Improvements

- Defect localization using YOLO detection
- Real-time camera inspection
- ONNX/TensorRT deployment
- Edge AI optimization
- Multi-class defect analysis

---

## Author

Sriharsh Kulkarni

RWTH Aachen University  
M.Sc. Robotic Systems Engineering