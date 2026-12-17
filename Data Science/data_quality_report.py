
import pandas as pd
import os

# ==========================================
# FILE PATHS
# ==========================================

original_file = "COMPLAINTS_RECEIVED_2020-2024.txt"
cleaned_file = "cleaned_vehicle_complaints.csv"

# ==========================================
# LOAD DATASET
# ==========================================

df = pd.read_csv(cleaned_file, low_memory=False)

original_df = pd.read_csv(
    original_file,
    sep="\t",
    low_memory=False
)

# ==========================================
# 1. DATASET OVERVIEW
# ==========================================

print("\n========== DATASET OVERVIEW ==========")

print("Dataset shape:", df.shape)
print("Total rows:", df.shape[0])
print("Total columns:", df.shape[1])

# ==========================================
# 2. FIRST 5 RECORDS
# ==========================================

print("\n========== FIRST 5 RECORDS ==========")
print(df.head())

# ==========================================
# 3. COLUMN INFORMATION
# ==========================================

print("\n========== COLUMN INFORMATION ==========")
df.info()

# ==========================================
# 4. NULL VALUE ANALYSIS
# ==========================================

print("\n========== NULL VALUE ANALYSIS ==========")

null_report = pd.DataFrame({
    "Column Name": df.columns,
    "Null Values": df.isnull().sum().values,
    "Null Percentage": (
        df.isnull().sum().values / len(df) * 100
    ).round(2)
})

print(null_report.to_string(index=False))

print("\nTotal null values:", df.isnull().sum().sum())

# Save null report
null_report.to_csv("null_value_report.csv", index=False)

# ==========================================
# 5. DUPLICATE ANALYSIS
# ==========================================

print("\n========== DUPLICATE ANALYSIS ==========")

duplicates = df.duplicated().sum()

print("Total duplicate rows:", duplicates)

# ==========================================
# 6. DATA TYPES
# ==========================================

print("\n========== DATA TYPES ==========")
print(df.dtypes)

# ==========================================
# 7. STATISTICAL SUMMARY
# ==========================================

print("\n========== STATISTICAL SUMMARY ==========")

summary = df.describe(include="all")

print(summary)

# Save dataset summary
summary.to_csv("dataset_summary.csv")

# ==========================================
# 8. SAVE EXISTING REPORTS
# ==========================================

print("\nReports saved successfully!")
print("1. null_value_report.csv")
print("2. dataset_summary.csv")

# ==========================================
# 9. DATA CLEANING SUMMARY
# THIS SECTION PRINTS AT THE END
# ==========================================

cleaning_report = []

# Dataset dimensions
cleaning_report.append({
    "Cleaning Check": "Total Rows",
    "Original Dataset": len(original_df),
    "Cleaned Dataset": len(df),
    "Change": len(original_df) - len(df)
})

cleaning_report.append({
    "Cleaning Check": "Total Columns",
    "Original Dataset": len(original_df.columns),
    "Cleaned Dataset": len(df.columns),
    "Change": len(original_df.columns) - len(df.columns)
})

# Duplicate analysis
cleaning_report.append({
    "Cleaning Check": "Duplicate Rows",
    "Original Dataset": original_df.duplicated().sum(),
    "Cleaned Dataset": df.duplicated().sum(),
    "Change": (
        original_df.duplicated().sum()
        - df.duplicated().sum()
    )
})

# Missing value comparison
for column in original_df.columns:

    if column in df.columns:

        original_nulls = original_df[column].isnull().sum()
        cleaned_nulls = df[column].isnull().sum()

        cleaning_report.append({
            "Cleaning Check": f"Missing Values - {column}",
            "Original Dataset": original_nulls,
            "Cleaned Dataset": cleaned_nulls,
            "Change": original_nulls - cleaned_nulls
        })

# Create cleaning summary DataFrame
cleaning_summary_df = pd.DataFrame(cleaning_report)

# Save new report
cleaning_summary_df.to_csv(
    "data_cleaning_summary.csv",
    index=False
)

# Print at the very end
print("\n========== DATA CLEANING SUMMARY ==========")

print(cleaning_summary_df.to_string(index=False))

print("\nData cleaning summary saved successfully!")
print("3. data_cleaning_summary.csv")
