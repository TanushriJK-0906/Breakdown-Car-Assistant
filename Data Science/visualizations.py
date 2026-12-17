
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

data = pd.read_csv("cleaned_vehicle_complaints.csv")

sns.set_theme(style="whitegrid")

# 1. Top 10 vehicle components
plt.figure(figsize=(12, 6))
components = data["COMPDESC"].value_counts().head(10)
sns.barplot(x=components.values, y=components.index)
plt.title("Top 10 Vehicle Components by Complaints")
plt.xlabel("Number of Complaints")
plt.ylabel("Vehicle Component")
plt.tight_layout()
plt.savefig("top_components.png")
plt.show()

# 2. Top 10 manufacturers
plt.figure(figsize=(12, 6))
manufacturers = data["MAKETXT"].value_counts().head(10)
sns.barplot(x=manufacturers.values, y=manufacturers.index)
plt.title("Top 10 Vehicle Manufacturers by Complaints")
plt.xlabel("Number of Complaints")
plt.ylabel("Manufacturer")
plt.tight_layout()
plt.savefig("top_manufacturers.png")
plt.show()

# 3. Crash-related complaints
plt.figure(figsize=(7, 5))
crash = data["CRASH"].value_counts().reindex(["Y", "N"])
plt.pie(
    crash.values,
    labels=["Crash", "No Crash"],
    autopct="%1.1f%%",
    startangle=90
)
plt.title("Crash-Related Complaints")
plt.tight_layout()
plt.savefig("crash_analysis.png")
plt.show()

# 4. Fire-related complaints
plt.figure(figsize=(7, 5))
fire = data["FIRE"].value_counts().reindex(["Y", "N"])
plt.pie(
    fire.values,
    labels=["Fire", "No Fire"],
    autopct="%1.1f%%",
    startangle=90
)
plt.title("Fire-Related Complaints")
plt.tight_layout()
plt.savefig("fire_analysis.png")
plt.show()

print("All visualisations created successfully!")
