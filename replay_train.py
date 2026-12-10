
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader, ConcatDataset

from model import FashionModel
from tasks import tasks

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Load Task 1 trained model
model = FashionModel().to(device)

model.load_state_dict(
    torch.load("model.pth", map_location=device)
)

model.train()

# Memory Replay:
# Use all Task 1 samples as memory for this initial experiment
memory_dataset = tasks[0]

# Combine old and new task data
combined_dataset = ConcatDataset([
    memory_dataset,
    tasks[1]
])

train_loader = DataLoader(
    combined_dataset,
    batch_size=64,
    shuffle=True
)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

print("Memory Replay Training Started...")

for epoch in range(3):

    total_loss = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    print(
        f"Epoch {epoch + 1}/3, "
        f"Loss: {total_loss / len(train_loader):.4f}"
    )

torch.save(
    model.state_dict(),
    "model_replay.pth"
)

print("Memory Replay Training Completed!")
print("Replay Model Saved Successfully!")
