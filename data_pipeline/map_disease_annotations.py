
import numpy as np
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

ANNOTATION_FILE = BASE_DIR / "data/raw/Data_description.csv"

SPECTRA_FILE = (
    BASE_DIR / "data/processed/leaf_spectra/13_G_pixel_spectra.npz"
)

OUTPUT_DIR = BASE_DIR / "data/processed/labelled_dataset"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "13_G_labelled_spectra.csv"

print("=" * 60)
print("TERRASPECTRA: DISEASE ANNOTATION MAPPING")
print("=" * 60)

# 1. Read original annotation data
annotations = pd.read_csv(
    ANNOTATION_FILE,
    sep=";",
    encoding="cp1252",
    header=None,
    skiprows=3
)

annotations = annotations.iloc[:, :6].copy()

annotations.columns = [
    "pot", "side", "leaf",
    "genotype", "treatment", "confidence"
]

annotations["pot"] = pd.to_numeric(
    annotations["pot"], errors="coerce"
)

annotations["leaf"] = pd.to_numeric(
    annotations["leaf"], errors="coerce"
)

annotations = annotations.dropna(
    subset=["pot", "side", "leaf", "treatment"]
)

# 2. Select Pot 13, Side G
selected = annotations[
    (annotations["pot"] == 13) &
    (annotations["side"].astype(str).str.strip() == "G")
].copy()

if selected.empty:
    raise ValueError("No matching annotations found.")

print("\nSelected annotations:")
print(selected.to_string(index=False))

# 3. Load spectral dataset
data = np.load(SPECTRA_FILE)

spectra = data["spectra"]
leaf_ids = data["leaf_ids"].astype(str)
rows = data["rows"]
columns = data["columns"]

print("\nLoaded spectral data:", spectra.shape)

# 4. Verify pixel and leaf information
if not (
    len(spectra) == len(leaf_ids) == len(rows) == len(columns)
):
    raise ValueError("Spectral dataset dimensions do not match.")

# 5. Match each leaf to its annotation
leaf_numbers = pd.Series(leaf_ids).str.extract(
    r"(\d+)"
)[0]

leaf_numbers = pd.to_numeric(
    leaf_numbers, errors="coerce"
).to_numpy()

labelled_frames = []

for _, annotation in selected.iterrows():

    leaf_number = int(annotation["leaf"])

    mask = leaf_numbers == leaf_number

    leaf_spectra = spectra[mask]

    if len(leaf_spectra) == 0:
        print(f"Warning: Leaf {leaf_number} not found.")
        continue

    frame = pd.DataFrame(
        leaf_spectra,
        columns=[
            f"band_{i+1}"
            for i in range(spectra.shape[1])
        ]
    )

    frame["row"] = rows[mask]
    frame["column"] = columns[mask]

    frame["pot"] = int(annotation["pot"])
    frame["side"] = annotation["side"]
    frame["leaf"] = leaf_number
    frame["genotype"] = annotation["genotype"]
    frame["treatment"] = annotation["treatment"]
    frame["confidence"] = annotation["confidence"]

    labelled_frames.append(frame)

if not labelled_frames:
    raise ValueError("No labelled spectral pixels generated.")

# 6. Combine results
final_dataset = pd.concat(
    labelled_frames,
    ignore_index=True
)

# 7. Save labelled dataset
final_dataset.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\n" + "=" * 60)
print("ANNOTATION MAPPING COMPLETED")
print("=" * 60)

print("Total labelled pixels:", len(final_dataset))

print("\nLeaf distribution:")
print(final_dataset["leaf"].value_counts())

print("\nDisease distribution:")
print(final_dataset["treatment"].value_counts())

print("\nConfidence distribution:")
print(final_dataset["confidence"].value_counts())

print("\nSaved dataset:")
print(OUTPUT_FILE)
