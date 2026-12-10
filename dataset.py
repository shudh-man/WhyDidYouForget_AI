
import torch
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

# Step 1: Convert images into tensors
transform = transforms.ToTensor()

# Step 2: Download Fashion-MNIST dataset
train_dataset = torchvision.datasets.FashionMNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

test_dataset = torchvision.datasets.FashionMNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

# Step 3: Dataset information
print("Dataset Loaded Successfully!")

print("Training Samples:", len(train_dataset))
print("Testing Samples:", len(test_dataset))

print("Image Shape:", train_dataset[0][0].shape)
print("First Image Label:", train_dataset[0][1])
