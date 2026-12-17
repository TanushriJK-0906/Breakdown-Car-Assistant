
import json
from collections import Counter

file_name = "automotive_faults (AIML fault prediction).json"

with open(file_name, "r", encoding="utf-8") as file:
    data = json.load(file)

labels = Counter(item["subcategory"] for item in data)

print("===== FAULT LABEL ANALYSIS =====")
print("Total records:", len(data))
print("Total unique faults:", len(labels))

print("\nFaults and their record counts:")

for fault, count in labels.items():
    print(f"{fault}: {count}")

print("\nLabel analysis completed!")
