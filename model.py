import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn

class CNN(nn.Module):
    def __init__(self, num_classes=10):
        super(CNN, self).__init__()

        # --- Feature Extractor ---
        # This is the "visual" part of the network.
        # It learns to detect increasingly complex features.
        self.features = nn.Sequential(

            # Block 1
            # Input:  [batch, 3,  32, 32]  -- 3 colour channels
            # Output: [batch, 32, 32, 32]  -- 32 feature maps
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),   # normalises activations -- stabilises training
            nn.ReLU(),
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 32x32 -> 16x16
            nn.Dropout2d(p=0.25),  # randomly zero out 25% of feature maps

            # Block 2
            # Input:  [batch, 32, 16, 16]
            # Output: [batch, 64, 16, 16]
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 16x16 -> 8x8
            nn.Dropout2d(p=0.25),
        )

        # --- Classifier ---
        # Takes the extracted features and maps them to class scores.
        # This is similar to the network we built in CartPole.
        self.classifier = nn.Sequential(
            nn.Linear(64 * 8 * 8, 512),  # flatten -> dense
            nn.ReLU(),
            nn.Dropout(p=0.5),           # stronger dropout before final layer
            nn.Linear(512, num_classes)  # 512 -> 10 class scores
        )

    def forward(self, x):
        x = self.features(x)       # extract visual features
        x = x.view(x.size(0), -1)  # flatten: [batch, 64, 8, 8] -> [batch, 4096]
        x = self.classifier(x)     # classify
        return x                   # raw scores (logits) for each of 10 classes


if __name__ == "__main__":
    model = CNN(num_classes=10)
    print("CNN Architecture:")
    print(model)

    # Trace a dummy batch through the network
    dummy_batch = torch.randn(4, 3, 32, 32)  # 4 images, 3 channels, 32x32
    output = model(dummy_batch)

    print(f"\nInput shape:  {dummy_batch.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output (logits):\n{output}")
    print(f"\nPredicted classes: {output.argmax(dim=1).tolist()}")