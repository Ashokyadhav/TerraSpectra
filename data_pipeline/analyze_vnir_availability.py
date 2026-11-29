import pandas as pd

path = "data/raw/VNIR_data.csv"

df = pd.read_csv(
    path,
    sep=";",
    skiprows=3,
    encoding="cp1252"
)

df.columns = [
    "pot", "genotype", "treatment",
    "G_initial", "D_initial"
] + [
    f"{side}_{i}"
    for i in range(1, 18)
    for side in ["G", "D"]
]

df["pot"] = pd.to_numeric(df["pot"], errors="coerce")

measurement_columns = df.columns[3:]

print("=" * 60)
print("TERRASPECTRA: VNIR ACQUISITION AVAILABILITY")
print("=" * 60)

print("\nTotal records:", len(df))

print("\nAvailability by acquisition column:")

for col in measurement_columns:
    available = df[col].notna().sum()

    infected = df[df["treatment"] == "Infected"][col].notna().sum()
    healthy = df[df["treatment"] == "Non-infected"][col].notna().sum()

    print(
        f"{col:12} | Total: {available:3} "
        f"| Infected: {infected:3} "
        f"| Non-infected: {healthy:3}"
    )

print("\nOverall treatment distribution:")
print(df["treatment"].value_counts())

output = "data/processed/vnir_availability_report.csv"

df.to_csv(output, index=False)

print("\nSaved:", output)