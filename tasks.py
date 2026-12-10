
import torch
from torchvision import datasets, transforms
from torch.utils.data import Subset

# Load Fashion-MNIST
transform = transforms.ToTensor()

dataset = datasets.FashionMNIST(
    root="./data",
    train=True,
    download=False,
    transform=transform
)

# Five sequential tasks
task_classes = [
    [0, 1],
    [2, 3],
    [4, 5],
    [6, 7],
    [8, 9]
]

# Create task datasets
tasks = []

for task_number, classes in enumerate(task_classes):

    indices = [
        i for i, (_, label) in enumerate(dataset)
        if label in classes
    ]

    task_dataset = Subset(dataset, indices)

    tasks.append(task_dataset)

    print(f"Task {task_number + 1}")
    print("Classes:", classes)
    print("Samples:", len(task_dataset))
    print("-" * 30)

print("All 5 Tasks Created Successfully!")
