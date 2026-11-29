import pandas as pd

PATH = "data/raw/Data_description.csv"

df = pd.read_csv(
    PATH,
    sep=";",
    encoding="cp1252",
    header=None,
    skiprows=3
)

df = df.iloc[:, :6].copy()

df.columns = [
    "pot",
    "side",
    "leaf",
    "genotype",
    "treatment",
    "confidence"
]

df["pot"] = pd.to_numeric(df["pot"], errors="coerce")
df["leaf"] = pd.to_numeric(df["leaf"], errors="coerce")
df["confidence"] = pd.to_numeric(
    df["confidence"], errors="coerce"
)

df["treatment"] = (
    df["treatment"].astype(str).str.strip()
)

print("=" * 60)
print("TERRASPECTRA: DISEASE DISTRIBUTION ANALYSIS")
print("=" * 60)

print("\nTotal annotation records:", len(df))

print("\nDisease distribution:")
print(df["treatment"].value_counts(dropna=False))

print("\nDisease distribution by confidence:")
print(pd.crosstab(df["treatment"], df["confidence"]))

print("\nDisease distribution by genotype:")
print(pd.crosstab(df["genotype"], df["treatment"]))

print("\nUnique pots:", df["pot"].nunique())

print("\nUnique pot-side combinations:", 
      df[["pot", "side"]].drop_duplicates().shape[0])

print("\nSample records:")
print(df.head(10).to_string(index=False))

output = "data/processed/disease_annotation_distribution.csv"

df.to_csv(output, index=False)

print("\nSaved report:", output)