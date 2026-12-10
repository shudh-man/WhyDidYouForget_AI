
import pandas as pd

data = {
    "Task": ["Task 1", "Task 2"],
    "Accuracy": [0.00, 97.00],
    "Average_Confidence": [92.87, 96.98]
}

df = pd.DataFrame(data)

df.to_csv("experimental_results.csv", index=False)

print("Experimental Results Saved Successfully!")
print(df)
