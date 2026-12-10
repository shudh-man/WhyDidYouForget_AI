import matplotlib.pyplot as plt
import numpy as np

models = ["Baseline", "Full Replay", "Small Replay"]

task1 = [0, 95.70, 78.94]
task2 = [97, 92.65, 97.32]

x = np.arange(len(models))
width = 0.35

plt.figure(figsize=(9, 5))

plt.bar(x - width/2, task1, width, label="Task 1")
plt.bar(x + width/2, task2, width, label="Task 2")

plt.xlabel("Models")
plt.ylabel("Accuracy (%)")
plt.title("Baseline vs Full Replay vs Small Replay")

plt.xticks(x, models)
plt.ylim(0, 110)
plt.legend()
plt.tight_layout()

plt.savefig("final_comparison.png")
plt.show()