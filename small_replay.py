
import torch
import torch.nn as nn
import torch.optim as optim
import random

from torch.utils.data import DataLoader, Subset, ConcatDataset

from model import FashionModel
from tasks import tasks

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Reproducibility
random.seed(42)
torch.manual_seed(42)

# Load Task 1 trained model
model = FashionModel().to(device)

model.load_state_dict(
    torch.load("model.pth", map_location=device)
)

model.train()

# Select only 500 Task 1 samples
memory_indices = random.sample(
    range(len(tasks[0])),
    500
)

memory_dataset = Subset(
    tasks[0],
    memory_indices
)

# Combine small memory with Task 2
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

print("Small Memory Replay Started...")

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
    "model_small_replay.pth"
)

print("Small Memory Replay Completed!")
print("Model Saved Successfully!")
