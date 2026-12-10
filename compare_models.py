
import matplotlib.pyplot as plt
import numpy as np

tasks = ["Task 1", "Task 2"]

baseline = [0.00, 97.00]
replay = [95.70, 92.65]

x = np.arange(len(tasks))
width = 0.35

plt.figure(figsize=(9, 5))

plt.bar(
    x - width/2,
    baseline,
    width,
    label="Baseline"
)

plt.bar(
    x + width/2,
    replay,
    width,
    label="Memory Replay"
)

plt.xticks(x, tasks)
plt.ylabel("Accuracy (%)")

plt.title("Baseline vs Memory Replay")

plt.ylim(0, 110)
plt.legend()
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig("model_comparison.png")

plt.show()

print("Model Comparison Graph Created Successfully!")
