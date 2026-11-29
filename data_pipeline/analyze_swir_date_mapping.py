
import pandas as pd
import csv
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "raw" / "SWIR_data.csv"
OUTPUT_DIR = BASE_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Read original CSV rows to extract acquisition dates
with open(DATA_FILE, "r", encoding="cp1252", newline="") as file:
    csv_rows = list(csv.reader(file, delimiter=";"))

# Third physical row contains acquisition dates
date_header = csv_rows[2]

# Extract 18 acquisition dates
dates = [
    date_header[i].strip()
    for i in range(3, 38, 2)
]

# Read SWIR metadata
df = pd.read_csv(
    DATA_FILE,
    sep=";",
    skiprows=3,
    encoding="cp1252",
    dtype=str,
    keep_default_na=False
)

# Keep only valid pot records
df["Pot [2]"] = pd.to_numeric(
    df["Pot [2]"],
    errors="coerce"
)

df = df[df["Pot [2]"].notna()].copy()

results = []

# Process each acquisition date
for i, date in enumerate(dates):

    g_column = df.columns[3 + 2 * i]
    d_column = df.columns[4 + 2 * i]

    for side, column in [("G", g_column), ("D", d_column)]:

        values = df[column].astype(str).str.strip()

        # Convert numerical leaf counts
        numeric_values = pd.to_numeric(
            values.replace("", pd.NA).replace("NA", pd.NA),
            errors="coerce"
        )

        valid = numeric_values.notna()

        # Identify disease groups
        infected = (
            df["Treatment [4]"].str.strip().str.lower()
            == "infected"
        )

        non_infected = (
            df["Treatment [4]"].str.strip().str.lower().isin(
                ["non-infected", "non infected", "healthy"]
            )
        )

        results.append({
            "DPI": date,
            "Side": side,
            "Pot_entries_with_leaf_counts": int(valid.sum()),
            "Total_leaf_count": int(numeric_values.sum()),
            "Infected_pots": int((valid & infected).sum()),
            "Non_infected_pots": int((valid & non_infected).sum()),
            "Infected_leaf_count": int(numeric_values[infected].sum()),
            "Non_infected_leaf_count": int(numeric_values[non_infected].sum()),
            "No_sampling_entries": int((values == "").sum()),
            "Technical_malfunction_entries": int((values == "NA").sum())
        })

# Generate report
report = pd.DataFrame(results)

output_file = OUTPUT_DIR / "swir_date_mapping_report.csv"

report.to_csv(output_file, index=False)

# Display results
print("\nSWIR DATE MAPPING REPORT")
print("=" * 70)

print(report.to_string(index=False))

print("\nTotal acquisition dates:", len(dates))
print("Total pots:", len(df))
print("Total date-side records:", len(report))

print("\nReport saved to:", output_file)
