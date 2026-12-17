
import pandas as pd

file_path = "COMPLAINTS_RECEIVED_2020-2024.txt"

print("===== CHECKING DATASET STRUCTURE =====")

data = pd.read_csv(
    file_path,
    sep="\t",
    header=None,
    dtype=str,
    nrows=5
)

print("\nNumber of columns:", len(data.columns))
print("Number of sample records:", len(data))

print("\n===== COLUMN DETAILS =====")

for i in range(len(data.columns)):
    print(f"Column {i}: {data.iloc[0, i][:100] if pd.notna(data.iloc[0, i]) else 'Empty'}")

print("\n===== FIRST 5 RECORDS =====")
print(data.to_string(index=False, header=False))

print("\nInspection completed!")
