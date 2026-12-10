import torch
from torch.utils.data import DataLoader
from model import FashionModel
from tasks import tasks

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = FashionModel().to(device)
model.load_state_dict(
    torch.load("model_small_replay.pth", map_location=device)
)
model.eval()

def evaluate(dataset, classes):
    loader = DataLoader(dataset, batch_size=64, shuffle=False)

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

    return 100 * correct / total

task1_accuracy = evaluate(tasks[0], [0, 1])
task2_accuracy = evaluate(tasks[1], [2, 3])

print("Small Memory Replay Results")
print("---------------------------")
print(f"Task 1 Accuracy: {task1_accuracy:.2f}%")
print(f"Task 2 Accuracy: {task2_accuracy:.2f}%")