

import pandas as pd
import csv
from pathlib import Path

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
OUTPUT_DIR = BASE_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VNIR_FILE = RAW_DIR / "VNIR_data.csv"
SWIR_FILE = RAW_DIR / "SWIR_data.csv"


# --------------------------------------------------
# 2. LOAD METADATA
# --------------------------------------------------

def load_metadata(file_path):

    df = pd.read_csv(
        file_path,
        sep=";",
        skiprows=3,
        encoding="cp1252",
        dtype=str,
        keep_default_na=False
    )

    df["Pot [2]"] = pd.to_numeric(
        df["Pot [2]"],
        errors="coerce"
    )

    df = df[df["Pot [2]"].notna()].copy()

    return df


vnir = load_metadata(VNIR_FILE)
swir = load_metadata(SWIR_FILE)


# --------------------------------------------------
# 3. EXTRACT ACQUISITION DATES
# --------------------------------------------------

with open(VNIR_FILE, "r", encoding="cp1252", newline="") as file:
    csv_rows = list(csv.reader(file, delimiter=";"))

date_header = csv_rows[2]

dates = [
    date_header[i].strip()
    for i in range(3, 38, 2)
]


# --------------------------------------------------
# 4. COMPARE POT-LEVEL AVAILABILITY
# --------------------------------------------------

results = []

for i, dpi in enumerate(dates):

    for side, offset in [("G", 0), ("D", 1)]:

        column_index = 3 + 2 * i + offset

        vnir_column = vnir.columns[column_index]
        swir_column = swir.columns[column_index]

        vnir_values = pd.to_numeric(
            vnir[vnir_column].replace(["", "NA"], pd.NA),
            errors="coerce"
        )

        swir_values = pd.to_numeric(
            swir[swir_column].replace(["", "NA"], pd.NA),
            errors="coerce"
        )

        # Available pot numbers
        vnir_pots = set(
            vnir.loc[
                vnir_values.notna(),
                "Pot [2]"
            ].astype(int)
        )

        swir_pots = set(
            swir.loc[
                swir_values.notna(),
                "Pot [2]"
            ].astype(int)
        )

        # Matching and mismatching pots
        common_pots = vnir_pots & swir_pots

        vnir_only = vnir_pots - swir_pots
        swir_only = swir_pots - vnir_pots

        results.append({

            "DPI": dpi,
            "Side": side,

            "VNIR_pots": len(vnir_pots),
            "SWIR_pots": len(swir_pots),

            "Common_pots": len(common_pots),

            "VNIR_only_pots": len(vnir_only),
            "SWIR_only_pots": len(swir_only),

            "Common_pot_numbers": ",".join(
                map(str, sorted(common_pots))
            ),

            "VNIR_only_numbers": ",".join(
                map(str, sorted(vnir_only))
            ),

            "SWIR_only_numbers": ",".join(
                map(str, sorted(swir_only))
            )
        })


# --------------------------------------------------
# 5. GENERATE COMPARISON REPORT
# --------------------------------------------------

report = pd.DataFrame(results)

output_file = OUTPUT_DIR / "vnir_swir_pot_matching_report.csv"

report.to_csv(output_file, index=False)


# --------------------------------------------------
# 6. DISPLAY SUMMARY
# --------------------------------------------------

print("\nVNIR-SWIR POT-LEVEL MATCHING REPORT")
print("=" * 85)

print(
    report[
        [
            "DPI",
            "Side",
            "VNIR_pots",
            "SWIR_pots",
            "Common_pots",
            "VNIR_only_pots",
            "SWIR_only_pots"
        ]
    ].to_string(index=False)
)

print("\nTOTAL SUMMARY")
print("=" * 50)

print("Total combinations:", len(report))

print(
    "Total common pot-side-date records:",
    report["Common_pots"].sum()
)

print(
    "Total VNIR-only records:",
    report["VNIR_only_pots"].sum()
)

print(
    "Total SWIR-only records:",
    report["SWIR_only_pots"].sum()
)


# --------------------------------------------------
# 7. IDENTIFY ALL MISMATCHES
# --------------------------------------------------

mismatches = report[
    (report["VNIR_only_pots"] > 0) |
    (report["SWIR_only_pots"] > 0)
]

print("\nMISMATCH INVESTIGATION")
print("=" * 50)

if mismatches.empty:

    print("No pot-level mismatches found.")

else:

    for _, row in mismatches.iterrows():

        print(f"\nDPI: {row['DPI']}, Side: {row['Side']}")

        print(
            "VNIR-only pots:",
            row["VNIR_only_numbers"] or "None"
        )

        print(
            "SWIR-only pots:",
            row["SWIR_only_numbers"] or "None"
        )

        print(
            "Common pots:",
            row["Common_pots"]
        )


# --------------------------------------------------
# 8. SAVE MISMATCH REPORT
# --------------------------------------------------

mismatch_file = OUTPUT_DIR / "vnir_swir_mismatch_report.csv"

mismatches.to_csv(mismatch_file, index=False)

print("\nREPORTS SAVED")
print("=" * 50)

print("Full report:", output_file)
print("Mismatch report:", mismatch_file)
