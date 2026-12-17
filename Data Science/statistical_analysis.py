
import pandas as pd

data = pd.read_csv("cleaned_vehicle_complaints.csv")

print("===== STATISTICAL ANALYSIS =====")

# 1. Vehicle year analysis
year_data = data["YEARTXT"].dropna()

print("\n1. VEHICLE YEAR STATISTICS")
print("Oldest model year:", int(year_data.min()))
print("Newest model year:", int(year_data.max()))
print("Average model year:", round(year_data.mean(), 2))

# 2. Top 10 model years by complaints
print("\n2. TOP 10 MODEL YEARS BY COMPLAINTS")
print(data["YEARTXT"].value_counts().head(10))

# 3. Crash percentage
crash_percentage = (data["CRASH"].eq("Y").mean()) * 100

print("\n3. CRASH PERCENTAGE:", round(crash_percentage, 2), "%")

# 4. Fire percentage
fire_percentage = (data["FIRE"].eq("Y").mean()) * 100

print("4. FIRE PERCENTAGE:", round(fire_percentage, 2), "%")

# 5. Average injuries and deaths per complaint
print("\n5. AVERAGE INJURIES PER COMPLAINT:",
      round(data["INJURED"].mean(), 4))

print("6. AVERAGE DEATHS PER COMPLAINT:",
      round(data["DEATHS"].mean(), 4))

# 7. Overall safety statistics
print("\n7. TOTAL SAFETY STATISTICS")
print("Crash complaints:", (data["CRASH"] == "Y").sum())
print("Fire complaints:", (data["FIRE"] == "Y").sum())
print("Total injuries:", data["INJURED"].sum())
print("Total deaths:", data["DEATHS"].sum())

print("\n===== STATISTICAL ANALYSIS COMPLETED =====")
