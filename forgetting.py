
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from model import FashionModel

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Load test dataset
dataset = datasets.FashionMNIST(
    root="./data",
    train=False,
    download=False,
    transform=transforms.ToTensor()
)

# Load Task 2 trained model
model = FashionModel().to(device)

model.load_state_dict(
    torch.load("model_task2.pth", map_location=device)
)

model.eval()

task_classes = {
    "Task 1": [0, 1],
    "Task 2": [2, 3]
}

results = {}

for task_name, classes in task_classes.items():

    indices = [
        i for i, (_, label) in enumerate(dataset)
        if label in classes
    ]

    test_data = Subset(dataset, indices)

    loader = DataLoader(
        test_data,
        batch_size=64,
        shuffle=False
    )

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            predictions = torch.argmax(outputs, dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    accuracy = 100 * correct / total

    results[task_name] = accuracy

    print(f"{task_name} Accuracy: {accuracy:.2f}%")

# Forgetting calculation
initial_task1_accuracy = 98.75

forgetting = initial_task1_accuracy - results["Task 1"]

print("\n----- Forgetting Analysis -----")
print(f"Initial Task 1 Accuracy: {initial_task1_accuracy:.2f}%")
print(f"Current Task 1 Accuracy: {results['Task 1']:.2f}%")
print(f"Forgetting: {forgetting:.2f} percentage points")
