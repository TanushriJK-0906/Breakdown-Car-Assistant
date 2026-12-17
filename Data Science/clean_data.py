
import pandas as pd
import os

input_file = "COMPLAINTS_RECEIVED_2020-2024.txt"
output_file = "cleaned_vehicle_complaints.csv"

# Official NHTSA field names
columns = [
    "CMPLID", "ODINO", "MFR_NAME", "MAKETXT", "MODELTXT",
    "YEARTXT", "CRASH", "FAILDATE", "FIRE", "INJURED",
    "DEATHS", "COMPDESC", "CITY", "STATE", "VIN",
    "DATEA", "LDATE", "MILES", "OCCURENCES", "CDESCR",
    "CMPL_TYPE", "POLICE_RPT_YN", "PURCH_DT", "ORIG_OWNER_YN",
    "ANTI_BRAKES_YN", "CRUISE_CONT_YN", "NUM_CYLS",
    "DRIVE_TRAIN", "FUEL_SYS", "FUEL_TYPE", "TRANS_TYPE",
    "VEH_SPEED", "DOT", "TIRE_SIZE", "LOC_OF_TIRE",
    "TIRE_FAIL_TYPE", "ORIG_EQUIP_YN", "MANUF_DT",
    "SEAT_TYPE", "RESTRAINT_TYPE", "DEALER_NAME",
    "DEALER_TEL", "DEALER_CITY", "DEALER_STATE",
    "DEALER_ZIP", "PROD_TYPE", "REPAIRED_YN",
    "MEDICAL_ATTN", "VEHICLES_TOWED_YN",
    "STATE_OF_INCIDENT", "VEHICLE_OPERATOR"
]

# Keep only useful, non-identifying fields
selected_columns = [
    "CMPLID", "MFR_NAME", "MAKETXT", "MODELTXT",
    "YEARTXT", "CRASH", "FIRE", "INJURED", "DEATHS",
    "COMPDESC", "LDATE", "MILES", "OCCURENCES",
    "PROD_TYPE", "REPAIRED_YN", "MEDICAL_ATTN",
    "VEHICLES_TOWED_YN"
]

print("===== VEHICLE DATA CLEANING =====")

if os.path.exists(output_file):
    os.remove(output_file)

total_rows = 0
saved_rows = 0

try:
    for chunk in pd.read_csv(
        input_file,
        sep="\t",
        header=None,
        names=columns,
        dtype=str,
        chunksize=50000,
        encoding="utf-8",
        encoding_errors="replace"
    ):

        total_rows += len(chunk)

        # Select relevant columns
        chunk = chunk[selected_columns].copy()

        # Remove extra spaces
        for col in chunk.columns:
            chunk[col] = chunk[col].str.strip()

        # Convert empty strings to missing values
        chunk = chunk.replace("", pd.NA)

        # Remove rows without component information
        chunk = chunk.dropna(subset=["COMPDESC"])

        # Convert numeric columns
        numeric_columns = [
            "YEARTXT", "INJURED", "DEATHS",
            "MILES", "OCCURENCES"
        ]

        for col in numeric_columns:
            chunk[col] = pd.to_numeric(
                chunk[col], errors="coerce"
            )

        # Remove unknown model years
        chunk.loc[chunk["YEARTXT"] == 9999, "YEARTXT"] = pd.NA

        # Convert complaint received date
        chunk["LDATE"] = pd.to_datetime(
            chunk["LDATE"],
            format="%Y%m%d",
            errors="coerce"
        )

        # Save valid records
        chunk.to_csv(
            output_file,
            mode="a",
            index=False,
            header=(saved_rows == 0)
        )

        saved_rows += len(chunk)

        print("Processed rows:", total_rows,
              "| Saved rows:", saved_rows)

    print("\n===== CLEANING COMPLETED =====")
    print("Total records processed:", total_rows)
    print("Records saved:", saved_rows)
    print("Output file:", output_file)

except Exception as e:
    print("Error during cleaning:", e)
