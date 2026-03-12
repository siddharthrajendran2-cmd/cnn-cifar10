# CNN Image Classifier — CIFAR-10

A Convolutional Neural Network trained from scratch in PyTorch to classify 
images across 10 categories, achieving ~78% accuracy on unseen test data.

## Results

| Metric | Value |
|---|---|
| Test Accuracy | 78.3% |
| Epochs trained | 20 |
| Framework | PyTorch |
| Dataset | CIFAR-10 (50,000 training images) |

![Training Curves](training_curves.png)
![Confusion Matrix](confusion_matrix.png)

## What is CIFAR-10?

60,000 small (32x32) colour images across 10 classes:
airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck.
The network learns to distinguish these purely from pixel values.

## Architecture

Two convolutional blocks for feature extraction followed by a fully 
connected classifier:
```
Input [3x32x32]
    → Conv Block 1: Conv2d(32) → BatchNorm → ReLU → Conv2d(32) → BatchNorm → ReLU → MaxPool → Dropout
    → Conv Block 2: Conv2d(64) → BatchNorm → ReLU → Conv2d(64) → BatchNorm → ReLU → MaxPool → Dropout
    → Flatten [4096]
    → Linear(512) → ReLU → Dropout
    → Linear(10)  → class scores
```

## Key Concepts

**Convolutional Layers** — learn spatial feature detectors (edges, textures, 
shapes) that are applied across the entire image regardless of position.

**BatchNorm** — normalises activations after each layer, stabilising training 
and allowing higher learning rates.

**Dropout** — randomly zeroes neurons during training, forcing redundant 
representations and reducing overfitting.

**CrossEntropyLoss** — measures how wrong the predicted probability 
distribution is versus the true label. Drives the network to assign 
high confidence to the correct class.

## Project Structure
```
cnn-cifar10/
├── model.py         # CNN architecture
├── dataset.py       # Data loading and visualisation
├── train.py         # Training loop
├── evaluate.py      # Confusion matrix and per-class accuracy
├── requirements.txt
├── sample_images.png
├── training_curves.png
└── confusion_matrix.png
```

## Setup & Usage
```bash
pip install -r requirements.txt

# Train
python train.py

# Evaluate
python evaluate.py
```

## What the Confusion Matrix Shows

The model performs strongest on automobiles, ships and airplanes. 
The most common confusions are between cats/dogs and deer/horses — 
visually similar classes that are genuinely hard even for humans at 32x32 resolution.
```

---

## Step 3 — Final Folder Check

Make sure your local `cnn-cifar10` folder has everything:
```
cnn-cifar10/
├── model.py
├── dataset.py
├── train.py
├── evaluate.py
├── requirements.txt
├── README.md
├── sample_images.png        ← from Day 1
├── training_curves.png      ← downloaded from Colab
├── confusion_matrix.png     ← downloaded from Colab
└── cnn_cifar10.pth          ← downloaded from Colab
```

Add a `.gitignore`:
```
.venv/
__pycache__/
*.pyc
data/