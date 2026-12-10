import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import FashionModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load test dataset
dataset = datasets.FashionMNIST(
    root="./data",
    train=False,
    download=False,
    transform=transforms.ToTensor()
)

# Task 1 classes
classes = [2, 3]

indices = [
    i for i, (_, label) in enumerate(dataset)
    if label in classes
]

from torch.utils.data import Subset
test_dataset = Subset(dataset, indices)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False
)

# Load model
model = FashionModel().to(device)

# NOTE: This creates a fresh model, not the trained one.
# Load trained weights
model.load_state_dict(
    torch.load("model_task2.pth", map_location=device)
)

model.eval()

correct = 0
total = 0

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        predictions = torch.argmax(outputs, dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

accuracy = 100 * correct / total

print(f"Task 2 Accuracy: {accuracy:.2f}%")