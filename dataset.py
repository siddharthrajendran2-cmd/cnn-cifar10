import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torchvision
import torchvision.transforms as transforms
import matplotlib
matplotlib.use("Agg")  # non-interactive backend -- saves files without needing a display window
import matplotlib.pyplot as plt
import numpy as np

CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck']

def get_dataloaders(batch_size=64):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
    ])

    train_set = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transform
    )
    test_set = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=transform
    )

    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=batch_size, shuffle=True
    )
    test_loader = torch.utils.data.DataLoader(
        test_set, batch_size=batch_size, shuffle=False
    )

    return train_loader, test_loader


def visualise_batch(train_loader):
    images, labels = next(iter(train_loader))
    images = images * 0.5 + 0.5

    fig, axes = plt.subplots(4, 4, figsize=(8, 8))
    for i, ax in enumerate(axes.flat):
        img = images[i].numpy().transpose(1, 2, 0)
        img = np.clip(img, 0, 1)
        ax.imshow(img)
        ax.set_title(CLASSES[labels[i]])
        ax.axis("off")

    plt.suptitle("Sample CIFAR-10 Images", fontsize=14)
    plt.tight_layout()
    plt.savefig("sample_images.png")
    plt.close()
    print("Sample images saved to sample_images.png")


if __name__ == "__main__":
    train_loader, test_loader = get_dataloaders()

    print(f"Training batches:  {len(train_loader)}")
    print(f"Test batches:      {len(test_loader)}")
    print(f"Training images:   {len(train_loader.dataset)}")
    print(f"Test images:       {len(test_loader.dataset)}")

    images, labels = next(iter(train_loader))
    print(f"Image batch shape: {images.shape}")
    print(f"Label batch shape: {labels.shape}")
    print(f"Pixel value range: [{images.min():.2f}, {images.max():.2f}]")

    visualise_batch(train_loader)