import pandas as pd
import os

file_path = "cleaned_vehicle_complaints.csv"

print("===== CLEANED DATASET VERIFICATION =====")

data = pd.read_csv(file_path)

print("\nTotal records:", len(data))
print("Total columns:", len(data.columns))

print("\nColumn names:")
print(data.columns.tolist())

print("\nFirst 5 records:")
print(data.head())

print("\nMissing values:")
print(data.isnull().sum())

print("\nDataset size:")
print(round(os.path.getsize(file_path) / (1024 * 1024), 2), "MB")

print("\nVerification completed!")