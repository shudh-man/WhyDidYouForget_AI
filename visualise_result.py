
import matplotlib.pyplot as plt
import numpy as np

# Replace these values with your actual confidence.py output
task_names = ["Task 1", "Task 2"]

accuracy = [0, 97]

confidence = [92.87, 96.98]  # Enter actual confidence values here

x = np.arange(len(task_names))
width = 0.35

plt.figure(figsize=(9, 5))

plt.bar(
    x - width / 2,
    accuracy,
    width,
    label="Accuracy"
)

plt.bar(
    x + width / 2,
    confidence,
    width,
    label="Average Confidence"
)

plt.xticks(x, task_names)
plt.ylabel("Percentage (%)")
plt.title("Confidence vs Accuracy Analysis")

plt.ylim(0, 110)
plt.legend()
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig("confidence_accuracy.png")

plt.show()

print("Graph Created Successfully!")
