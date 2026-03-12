import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import itertools

from dataset import get_dataloaders
from model import CNN

CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck']

def plot_confusion_matrix(cm):
    plt.figure(figsize=(10, 8))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("Confusion Matrix — CIFAR-10")
    plt.colorbar()

    ticks = range(len(CLASSES))
    plt.xticks(ticks, CLASSES, rotation=45, ha="right")
    plt.yticks(ticks, CLASSES)

    # Write the count inside each cell
    thresh = cm.max() / 2
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, format(cm[i, j], "d"),
                 ha="center", va="center",
                 color="white" if cm[i, j] > thresh else "black")

    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png")
    plt.close()
    print("Confusion matrix saved to confusion_matrix.png")


def evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, test_loader = get_dataloaders(batch_size=64)

    model = CNN(num_classes=10)
    model.load_state_dict(torch.load("cnn_cifar10.pth", map_location=device))
    model.to(device)
    model.eval()

    all_preds  = []
    all_labels = []

    print("Evaluating model...")
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)

    # Overall accuracy
    acc = (all_preds == all_labels).mean() * 100
    print(f"\nOverall Test Accuracy: {acc:.2f}%\n")

    # Per class breakdown
    print("Per-class breakdown:")
    print(classification_report(all_labels, all_preds, target_names=CLASSES))

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    plot_confusion_matrix(cm)


if __name__ == "__main__":
    evaluate()