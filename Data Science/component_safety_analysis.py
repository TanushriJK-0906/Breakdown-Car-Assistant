
import pandas as pd

data = pd.read_csv("cleaned_vehicle_complaints.csv")

print("===== COMPONENT-WISE SAFETY ANALYSIS =====")

# Group complaints by vehicle component
result = data.groupby("COMPDESC").agg(
    Total_Complaints=("CMPLID", "count"),
    Crash_Cases=("CRASH", lambda x: (x == "Y").sum()),
    Fire_Cases=("FIRE", lambda x: (x == "Y").sum()),
    Total_Injuries=("INJURED", "sum"),
    Total_Deaths=("DEATHS", "sum")
)

# Sort by total complaints
result = result.sort_values(
    by="Total_Complaints",
    ascending=False
)

print("\nTOP 10 COMPONENTS - SAFETY DETAILS")
print(result.head(10).to_string())

# Save results
result.to_csv("component_safety_results.csv")

print("\nResults saved to component_safety_results.csv")
print("\n===== ANALYSIS COMPLETED =====")

