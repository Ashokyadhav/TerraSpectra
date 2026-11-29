
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"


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

    return df[df["Pot [2]"].notna()].copy()


vnir = load_metadata(RAW_DIR / "VNIR_data.csv")
swir = load_metadata(RAW_DIR / "SWIR_data.csv")

# DPI 10 is acquisition date index 9
date_index = 7
g_column_index = 3 + (2 * date_index)

vnir_column = vnir.columns[g_column_index]
swir_column = swir.columns[g_column_index]

print("\nCOLUMN VERIFICATION")
print("=" * 60)
print("VNIR column:", vnir_column)
print("SWIR column:", swir_column)

# Display values for pots 23 and 47
for pot in [23, 47]:

    vnir_value = vnir.loc[
        vnir["Pot [2]"] == pot, vnir_column
    ].tolist()

    swir_value = swir.loc[
        swir["Pot [2]"] == pot, swir_column
    ].tolist()

    print(f"\nPot {pot}")
    print("VNIR value:", vnir_value)
    print("SWIR value:", swir_value)


# Recalculate available pot sets
vnir_values = pd.to_numeric(
    vnir[vnir_column].replace(["", "NA"], pd.NA),
    errors="coerce"
)

swir_values = pd.to_numeric(
    swir[swir_column].replace(["", "NA"], pd.NA),
    errors="coerce"
)

vnir_pots = set(
    vnir.loc[vnir_values.notna(), "Pot [2]"].astype(int)
)

swir_pots = set(
    swir.loc[swir_values.notna(), "Pot [2]"].astype(int)
)

print("\nFINAL VERIFICATION")
print("=" * 60)

print("VNIR available pots:", len(vnir_pots))
print("SWIR available pots:", len(swir_pots))
print("Common pots:", len(vnir_pots & swir_pots))
print("VNIR-only pots:", sorted(vnir_pots - swir_pots))
print("SWIR-only pots:", sorted(swir_pots - vnir_pots))
