import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dataset import get_dataloaders
from model import CNN

def train():
    # --- Setup ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}\n")

    train_loader, test_loader = get_dataloaders(batch_size=64)
    model = CNN(num_classes=10).to(device)

    # CrossEntropyLoss for multi-class classification
    criterion = nn.CrossEntropyLoss()

    # Adam optimizer -- same as CartPole
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    # Learning rate scheduler -- halves LR if val loss stops improving
    # This helps squeeze out the last few percent of accuracy
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=3, factor=0.5
    )

    num_epochs = 30
    train_losses, val_losses = [], []
    train_accs,   val_accs   = [], []

    for epoch in range(num_epochs):

        # ---- Training Phase ----
        model.train()  # enable dropout and batchnorm training behaviour
        running_loss    = 0.0
        correct, total  = 0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()           # clear old gradients
            outputs = model(images)         # forward pass
            loss = criterion(outputs, labels)  # compute loss
            loss.backward()                 # backpropagate
            optimizer.step()               # update weights

            running_loss += loss.item()
            predicted = outputs.argmax(dim=1)
            correct  += (predicted == labels).sum().item()
            total    += labels.size(0)

        train_loss = running_loss / len(train_loader)
        train_acc  = 100 * correct / total
        train_losses.append(train_loss)
        train_accs.append(train_acc)

        # ---- Validation Phase ----
        model.eval()   # disable dropout, use running stats for batchnorm
        running_loss   = 0.0
        correct, total = 0, 0

        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs  = model(images)
                loss     = criterion(outputs, labels)

                running_loss += loss.item()
                predicted = outputs.argmax(dim=1)
                correct  += (predicted == labels).sum().item()
                total    += labels.size(0)

        val_loss = running_loss / len(test_loader)
        val_acc  = 100 * correct / total
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        # Step scheduler based on validation loss
        scheduler.step(val_loss)

        print(f"Epoch {epoch+1:2d}/{num_epochs} | "
              f"Train Loss: {train_loss:.3f} | Train Acc: {train_acc:.1f}% | "
              f"Val Loss: {val_loss:.3f} | Val Acc: {val_acc:.1f}%")

    # Save model
    torch.save(model.state_dict(), "cnn_cifar10.pth")
    print("\nModel saved to cnn_cifar10.pth")

    # Plot results
    plot_results(train_losses, val_losses, train_accs, val_accs)


def plot_results(train_losses, val_losses, train_accs, val_accs):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Loss curve
    ax1.plot(train_losses, label="Train Loss", color="steelblue")
    ax1.plot(val_losses,   label="Val Loss",   color="orange")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss over Training")
    ax1.legend()

    # Accuracy curve
    ax2.plot(train_accs, label="Train Accuracy", color="steelblue")
    ax2.plot(val_accs,   label="Val Accuracy",   color="orange")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("Accuracy over Training")
    ax2.legend()

    plt.tight_layout()
    plt.savefig("training_curves.png")
    plt.close()
    print("Training curves saved to training_curves.png")


if __name__ == "__main__":
    train()