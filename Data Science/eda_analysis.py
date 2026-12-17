import pandas as pd

data = pd.read_csv("cleaned_vehicle_complaints.csv")

print("===== EXPLORATORY DATA ANALYSIS =====")

print("\n1. TOP 10 VEHICLE COMPONENTS")
print(data["COMPDESC"].value_counts().head(10))

print("\n2. TOP 10 VEHICLE MANUFACTURERS")
print(data["MAKETXT"].value_counts().head(10))

print("\n3. TOP 10 VEHICLE MODELS")
print(data["MODELTXT"].value_counts().head(10))

print("\n4. COMPLAINTS INVOLVING CRASHES")
print(data["CRASH"].value_counts())

print("\n5. COMPLAINTS INVOLVING FIRES")
print(data["FIRE"].value_counts())

print("\n6. TOTAL INJURIES:", data["INJURED"].sum())
print("7. TOTAL DEATHS:", data["DEATHS"].sum())

print("\n===== EDA COMPLETED =====")