
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from model import FashionModel

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

dataset = datasets.FashionMNIST(
    root="./data",
    train=False,
    download=False,
    transform=transforms.ToTensor()
)

model = FashionModel().to(device)

model.load_state_dict(
    torch.load("model_replay.pth", map_location=device)
)

model.eval()

task_classes = {
    "Task 1": [0, 1],
    "Task 2": [2, 3]
}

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

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    accuracy = 100 * correct / total

    print(f"{task_name} Replay Accuracy: {accuracy:.2f}%")

print("\nReplay Evaluation Completed!")
