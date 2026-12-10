
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

# Load dataset
transform = transforms.ToTensor()

train_dataset = torchvision.datasets.FashionMNIST(
    root="./data",
    train=True,
    download=False,
    transform=transform
)

# Class names
classes = [
    "T-shirt", "Trouser", "Pullover",
    "Dress", "Coat", "Sandal",
    "Shirt", "Sneaker", "Bag", "Ankle boot"
]

# Display 10 images
plt.figure(figsize=(12, 5))

for i in range(10):
    image, label = train_dataset[i]

    plt.subplot(2, 5, i + 1)
    plt.imshow(image.squeeze(), cmap="gray")
    plt.title(classes[label])
    plt.axis("off")

plt.tight_layout()
plt.show()
