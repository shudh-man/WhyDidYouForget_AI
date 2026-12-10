import pandas as pd

data = {
    "Model": ["Baseline", "Full Replay", "Small Replay"],
    "Task 1 Accuracy": [0, 95.70, 78.94],
    "Task 2 Accuracy": [97, 92.65, 97.32]
}

df = pd.DataFrame(data)

df.to_csv("final_results.csv", index=False)

print("Final Results Saved Successfully!")
print(df)