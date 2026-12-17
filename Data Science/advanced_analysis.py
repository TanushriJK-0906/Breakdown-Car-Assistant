
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================
# FILE PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "cleaned_vehicle_complaints.csv"

MIN_COMPLAINTS = 1000

# ==========================================
# LOAD DATA
# ==========================================

print("=" * 65)
print("       ADVANCED VEHICLE DATA ANALYSIS")
print("=" * 65)

data = pd.read_csv(DATA_PATH, low_memory=False)

print("\nDataset loaded successfully!")
print("Total records:", len(data))

# ==========================================
# 1. YEAR-WISE COMPLAINT TREND
# ==========================================

print("\n1. YEAR-WISE COMPLAINT ANALYSIS")

data["LDATE"] = pd.to_datetime(data["LDATE"], errors="coerce")
data["Complaint_Year"] = data["LDATE"].dt.year

year_data = data[
    data["Complaint_Year"].between(2020, 2024)
].copy()

year_result = year_data.groupby("Complaint_Year").agg(
    Total_Complaints=("CMPLID", "count"),
    Crash_Cases=("CRASH", lambda x: (x == "Y").sum()),
    Fire_Cases=("FIRE", lambda x: (x == "Y").sum()),
    Total_Injuries=("INJURED", "sum"),
    Total_Deaths=("DEATHS", "sum")
).reset_index()

year_result.to_csv(
    BASE_DIR / "year_wise_analysis.csv",
    index=False
)

print(year_result.to_string(index=False))

plt.figure(figsize=(10, 6))

plt.plot(
    year_result["Complaint_Year"],
    year_result["Total_Complaints"],
    marker="o",
    linewidth=2
)

plt.title("Vehicle Complaints: 2020–2024")
plt.xlabel("Complaint Year")
plt.ylabel("Number of Complaints")
plt.xticks([2020, 2021, 2022, 2023, 2024])
plt.grid(True)
plt.tight_layout()

plt.savefig(BASE_DIR / "year_wise_trend.png")
plt.close()

# ==========================================
# 2. COMPONENT-WISE SAFETY PERCENTAGES
# ==========================================

print("\n2. COMPONENT-WISE SAFETY ANALYSIS")

component_result = data.groupby("COMPDESC").agg(
    Total_Complaints=("CMPLID", "count"),
    Crash_Cases=("CRASH", lambda x: (x == "Y").sum()),
    Fire_Cases=("FIRE", lambda x: (x == "Y").sum()),
    Total_Injuries=("INJURED", "sum"),
    Total_Deaths=("DEATHS", "sum")
)

component_result["Crash_Percentage"] = (
    component_result["Crash_Cases"]
    / component_result["Total_Complaints"] * 100
).round(2)

component_result["Fire_Percentage"] = (
    component_result["Fire_Cases"]
    / component_result["Total_Complaints"] * 100
).round(2)

component_result = component_result.sort_values(
    "Total_Complaints",
    ascending=False
)

component_result.to_csv(
    BASE_DIR / "advanced_component_analysis.csv"
)

print("\nTOP 10 COMPONENTS BY COMPLAINTS")
print(component_result.head(10).to_string())

top_components = component_result.head(10).sort_values(
    "Crash_Percentage"
)

plt.figure(figsize=(12, 7))

plt.barh(
    top_components.index,
    top_components["Crash_Percentage"]
)

plt.title("Crash Percentage by Vehicle Component")
plt.xlabel("Crash Cases (% of Component Complaints)")
plt.ylabel("Vehicle Component")
plt.tight_layout()

plt.savefig(BASE_DIR / "component_crash_percentage.png")
plt.close()

# ==========================================
# 3. MANUFACTURER-WISE SAFETY COMPARISON
# ==========================================

print("\n3. MANUFACTURER SAFETY COMPARISON")

manufacturer_result = data.groupby("MAKETXT").agg(
    Total_Complaints=("CMPLID", "count"),
    Crash_Cases=("CRASH", lambda x: (x == "Y").sum()),
    Fire_Cases=("FIRE", lambda x: (x == "Y").sum()),
    Total_Injuries=("INJURED", "sum"),
    Total_Deaths=("DEATHS", "sum")
)

manufacturer_result["Crash_Percentage"] = (
    manufacturer_result["Crash_Cases"]
    / manufacturer_result["Total_Complaints"] * 100
).round(2)

manufacturer_result["Fire_Percentage"] = (
    manufacturer_result["Fire_Cases"]
    / manufacturer_result["Total_Complaints"] * 100
).round(2)

manufacturer_result["Injury_Complaints_Percentage"] = (
    data.assign(Has_Injury=data["INJURED"] > 0)
    .groupby("MAKETXT")["Has_Injury"]
    .mean() * 100
).round(2)

manufacturer_result = manufacturer_result.sort_values(
    "Total_Complaints",
    ascending=False
)

manufacturer_result.to_csv(
    BASE_DIR / "manufacturer_safety_comparison.csv"
)

top_manufacturers = manufacturer_result.head(10)

print("\nTOP 10 MANUFACTURERS")
print(top_manufacturers.to_string())

plot_data = top_manufacturers.sort_values(
    "Crash_Percentage"
)

plt.figure(figsize=(12, 7))

plt.barh(
    plot_data.index,
    plot_data["Crash_Percentage"]
)

plt.title("Crash Complaint Percentage by Manufacturer")
plt.xlabel("Crash Cases (% of Manufacturer Complaints)")
plt.ylabel("Manufacturer")
plt.tight_layout()

plt.savefig(BASE_DIR / "manufacturer_crash_comparison.png")
plt.close()

# ==========================================
# 4. ADVANCED INSIGHTS WITH MINIMUM SAMPLE
# ==========================================

print("\n" + "=" * 65)
print("             ADVANCED ANALYSIS INSIGHTS")
print("=" * 65)

if not year_result.empty:

    highest_year = year_result.loc[
        year_result["Total_Complaints"].idxmax()
    ]

    print(
        "\nYear with highest complaints:",
        int(highest_year["Complaint_Year"])
    )

    print(
        "Number of complaints:",
        int(highest_year["Total_Complaints"])
    )

# Component insights with minimum 1000 complaints

eligible_components = component_result[
    component_result["Total_Complaints"] >= MIN_COMPLAINTS
]

if not eligible_components.empty:

    highest_crash_component = eligible_components[
        "Crash_Percentage"
    ].idxmax()

    highest_fire_component = eligible_components[
        "Fire_Percentage"
    ].idxmax()

    print("\nCOMPONENT INSIGHTS")
    print(
        "Minimum complaints required:",
        MIN_COMPLAINTS
    )

    print(
        "\nHighest crash percentage:",
        highest_crash_component
    )

    print(
        "Crash percentage:",
        eligible_components.loc[
            highest_crash_component,
            "Crash_Percentage"
        ],
        "%"
    )

    print(
        "\nHighest fire percentage:",
        highest_fire_component
    )

    print(
        "Fire percentage:",
        eligible_components.loc[
            highest_fire_component,
            "Fire_Percentage"
        ],
        "%"
    )

# Manufacturer insights with minimum 1000 complaints

eligible_manufacturers = manufacturer_result[
    manufacturer_result["Total_Complaints"] >= MIN_COMPLAINTS
]

if not eligible_manufacturers.empty:

    highest_crash_manufacturer = eligible_manufacturers[
        "Crash_Percentage"
    ].idxmax()

    highest_fire_manufacturer = eligible_manufacturers[
        "Fire_Percentage"
    ].idxmax()

    print("\nMANUFACTURER INSIGHTS")

    print(
        "\nHighest crash complaint percentage:",
        highest_crash_manufacturer
    )

    print(
        "Crash percentage:",
        eligible_manufacturers.loc[
            highest_crash_manufacturer,
            "Crash_Percentage"
        ],
        "%"
    )

    print(
        "\nHighest fire complaint percentage:",
        highest_fire_manufacturer
    )

    print(
        "Fire percentage:",
        eligible_manufacturers.loc[
            highest_fire_manufacturer,
            "Fire_Percentage"
        ],
        "%"
    )

# ==========================================
# 5. IMPORTANT LIMITATIONS
# ==========================================

print("\n" + "=" * 65)
print("IMPORTANT DATA LIMITATIONS")
print("=" * 65)

print(
    "\n1. Percentages describe submitted complaints, "
    "not actual vehicle failure rates."
)

print(
    "2. Manufacturer comparisons are not adjusted for "
    "vehicle sales or total vehicles on the road."
)

print(
    "3. A minimum sample of 1000 complaints is used "
    "for the final category comparisons."
)

print(
    "4. The dataset represents US vehicle complaints."
)

# ==========================================
# COMPLETION
# ==========================================

print("\n" + "=" * 65)
print("       ADVANCED ANALYSIS COMPLETED")
print("=" * 65)

print("\nGenerated files:")

files = [
    "year_wise_analysis.csv",
    "advanced_component_analysis.csv",
    "manufacturer_safety_comparison.csv",
    "year_wise_trend.png",
    "component_crash_percentage.png",
    "manufacturer_crash_comparison.png"
]

for file in files:
    print("-", file)
