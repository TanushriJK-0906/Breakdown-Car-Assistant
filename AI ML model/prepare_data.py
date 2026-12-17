
import json
import pandas as pd

# Read the original dataset
with open("automotive_faults (AIML fault prediction).json", "r", encoding="utf-8") as file:
    data = json.load(file)

# Prepare the data
records = []

for item in data:
    records.append({
        "category": item["category"],
        "subcategory": item["subcategory"],
        "symptoms": ", ".join(item["symptoms"])
    })

# Convert into a CSV file
df = pd.DataFrame(records)
df.to_csv("cleaned_car_faults.csv", index=False)

print("Dataset prepared successfully!")
print("Total records:", len(df))
print(df.head())
