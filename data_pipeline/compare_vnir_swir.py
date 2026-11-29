
import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"

VNIR_FILE = PROCESSED_DIR / "vnir_date_mapping_report.csv"
SWIR_FILE = PROCESSED_DIR / "swir_date_mapping_report.csv"

# Load reports
vnir = pd.read_csv(VNIR_FILE, dtype={"DPI": str})
swir = pd.read_csv(SWIR_FILE, dtype={"DPI": str})

# Rename columns to distinguish modalities
vnir = vnir.rename(columns={
    column: f"VNIR_{column}"
    for column in vnir.columns
    if column not in ["DPI", "Side"]
})

swir = swir.rename(columns={
    column: f"SWIR_{column}"
    for column in swir.columns
    if column not in ["DPI", "Side"]
})

# Merge using acquisition date and side
comparison = pd.merge(
    vnir,
    swir,
    on=["DPI", "Side"],
    how="outer"
)

# Compare leaf counts
comparison["Leaf_count_difference"] = (
    comparison["VNIR_Total_leaf_count"]
    - comparison["SWIR_Total_leaf_count"]
)

comparison["Matching_leaf_counts"] = (
    comparison["VNIR_Total_leaf_count"]
    == comparison["SWIR_Total_leaf_count"]
)

# Save report
output_file = PROCESSED_DIR / "vnir_swir_comparison_report.csv"
comparison.to_csv(output_file, index=False)

# Display results
print("\nVNIR-SWIR COMPARISON REPORT")
print("=" * 75)

print(
    comparison[
        [
            "DPI",
            "Side",
            "VNIR_Total_leaf_count",
            "SWIR_Total_leaf_count",
            "Leaf_count_difference",
            "Matching_leaf_counts"
        ]
    ].to_string(index=False)
)

print("\nTotal date-side combinations:", len(comparison))

print(
    "Matching leaf-count combinations:",
    comparison["Matching_leaf_counts"].sum()
)

print(
    "Different leaf-count combinations:",
    (~comparison["Matching_leaf_counts"]).sum()
)

print("\nReport saved to:", output_file)
